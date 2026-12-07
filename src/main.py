'''
ZK-Audit FL - Main Entry Point

Unified interface for running all 4 experiment groups:
- G1: FedAvg baseline (no audit)
- G2: FedAvg + Audit
- G3: FedAvg + Attack (no audit)
- G4: FedAvg + Attack + Audit
'''

import argparse
import random
import time
import json
import platform
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader
from src.fl.server import ZKAuditServer
from src.fl.client import ZKAuditClient, MaliciousClient
from src.utils.fed_utils import get_dataset, get_time, TensorDataset
from src.fl.models import init_model
from src.utils.metrics_collector import MetricsCollector, get_metrics_collector
from src.utils.visualization import generate_all_visualizations


def setup_random_seeds(seed: int):
    '''Set random seeds for reproducibility.'''

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data_partition(
    dataset_name: str,
    data_path: str,
    num_clients: int,
    alpha: float = 0.5,
    seed: int = 0,
):
    '''Load and partition dataset among clients.

    Args:
        dataset_name: Dataset name (MNIST, FashionMNIST, CIFAR10)
        data_path: Data directory path
        num_clients: Number of clients
        alpha: Dirichlet distribution parameter (lower = more Non-IID)
        seed: Random seed

    Returns:
        Tuple of (client_trainsets, testset)
    '''

    channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = (
        get_dataset(dataset_name, data_path=data_path)
    )
    client_indices = partition_data_dirichlet(
        dst_train, num_clients, num_classes, alpha, seed
    )
    client_trainsets = []
    for client_id in range(num_clients):
        indices = client_indices[client_id]
        images = torch.stack([dst_train[i][0] for i in indices])
        labels = torch.tensor([dst_train[i][1] for i in indices], dtype=torch.long)
        client_trainsets.append(TensorDataset(images, labels))
    return client_trainsets, dst_test, num_classes, channel, im_size


def partition_data_dirichlet(
    dataset, num_clients: int, num_classes: int, alpha: float, seed: int
) -> List[List[int]]:
    '''Partition data using Dirichlet distribution (Non-IID).

    Args:
        dataset: Full training dataset
        num_clients: Number of clients
        num_classes: Number of classes
        alpha: Dirichlet concentration parameter
        seed: Random seed

    Returns:
        List of index lists for each client
    '''

    np.random.seed(seed)
    class_indices = [[] for _ in range(num_classes)]
    for idx, (_, label) in enumerate(dataset):
        class_indices[label].append(idx)
    client_indices = [[] for _ in range(num_clients)]
    for cls_idx in range(num_classes):
        indices = class_indices[cls_idx].copy()
        np.random.shuffle(indices)
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        proportions = np.array([p * len(indices) for p in proportions])
        proportions = proportions / proportions.sum()
        proportions = (np.cumsum(proportions) * len(indices)).astype(int)[:-1]
        splits = np.split(indices, proportions)
        for client_id, split in enumerate(splits):
            client_indices[client_id].extend(split.tolist())
    return client_indices


def create_clients(
    client_trainsets,
    testset,
    num_classes,
    channel,
    im_size,
    args,
    malicious_ids: set = None,
    attack_type: str = None,
):
    '''Create client instances.

    Args:
        client_trainsets: Training datasets for each client
        testset: Global test dataset
        num_classes: Number of classes
        channel: Number of image channels
        im_size: Image size
        args: Command line arguments
        malicious_ids: Set of malicious client IDs
        attack_type: Type of attack for malicious clients

    Returns:
        List of client instances
    '''

    clients = []
    gpu_ids = [int(x) for x in args.gpu_ids.split(',')]
    for client_id, trainset in enumerate(client_trainsets):
        gpu_idx = client_id % len(gpu_ids)
        device = f'cuda:{gpu_ids[gpu_idx]}' if torch.cuda.is_available() else 'cpu'
        if malicious_ids and client_id in malicious_ids:
            client = MaliciousClient(
                client_id=client_id,
                device=device,
                trainset=trainset,
                testset=testset,
                attack_type=attack_type,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
        else:
            client = ZKAuditClient(
                client_id=client_id,
                device=device,
                trainset=trainset,
                testset=testset,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
        clients.append(client)
    return clients


def run_experiment_group(
    exp_group: str, args, clients: List, num_rounds: int, seed: int
) -> Dict:
    '''Run a single experiment group.

    Args:
        exp_group: Experiment group name (g1, g2, g3, g4)
        args: Command line arguments
        clients: List of client instances
        num_rounds: Number of training rounds
        seed: Random seed

    Returns:
        Experiment results dictionary
    '''

    print(f'\n{"============================================================"}')
    print(f'Running Experiment Group: {exp_group.upper()}')
    print(f'Seed: {seed}, Rounds: {num_rounds}')
    print(f'{"============================================================"}\n')
    enable_audit = exp_group in ('g2', 'g4')
    enable_attack = exp_group in ('g3', 'g4')
    server = ZKAuditServer(args)
    if enable_audit:
        server.initialize_audit(
            use_blockchain=args.use_real_blockchain, blockchain_url=args.blockchain_url
        )
    server.register_clients(clients)
    test_loader = DataLoader(
        clients[0].testset, batch_size=args.batch_size, shuffle=False
    )
    for client in clients:
        client.set_test_dataloader(test_loader)
    results = {
        'group': exp_group,
        'seed': seed,
        'rounds': [],
        'accuracy_history': [],
        'loss_history': [],
        'acceptance_rate': [],
        'audit_stats': None,
    }
    for round_idx in range(num_rounds):
        print(f'\n--- Round {round_idx + 1}/{num_rounds} ---')
        participant_ids = list(range(len(clients)))
        round_result = server.execute_round(participant_ids, enable_audit=enable_audit)
        results['rounds'].append(round_idx + 1)
        results['accuracy_history'].append(round_result['accuracy'])
        results['loss_history'].append(round_result['loss'])
        if enable_audit:
            acceptance_rate = round_result['accepted'] / len(participant_ids)
            results['acceptance_rate'].append(acceptance_rate)
    if enable_audit:
        results['audit_stats'] = server.get_audit_stats()
    batch_name = getattr(
        args, 'experiment_name', f'{args.dataset}_{time.strftime("%Y%m%d_%H%M%S")}'
    )
    output_dir = Path(args.output_dir) / batch_name / args.dataset / f'seed_{seed}'
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = output_dir / f'{exp_group}_metrics.csv'
    import pandas as pd

    pd.DataFrame(
        {
            'round': results['rounds'],
            'accuracy': results['accuracy_history'],
            'loss': results['loss_history'],
        }
    ).to_csv(metrics_file, index=False)
    results_file = output_dir / f'{exp_group}_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'\n{get_time()} {exp_group.upper()} complete!')
    print(f'Final accuracy: {results["accuracy_history"][-1]:.4f}')
    if enable_audit:
        print(
            f'Avg acceptance rate: {sum(results["acceptance_rate"]) / len(results["acceptance_rate"]):.2%}'
        )
    return results


def run_all_experiments(args):
    '''Run all 4 experiment groups with multiple seeds.

    Args:
        args: Command line arguments
    '''

    print(f'{get_time()} Starting ZK-Audit FL Experiments')
    print(f'Dataset: {args.dataset}')
    print(f'Clients: {args.num_clients}')
    print(f'Rounds: {args.num_rounds}')
    print(f'Seeds: {args.seeds}')
    batch_name = args.experiment_name
    batch_dir = Path(args.output_dir) / batch_name
    batch_dir.mkdir(parents=True, exist_ok=True)
    with open(batch_dir / 'batch_info.json', 'w') as f:
        json.dump(
            {
                'batch_name': batch_name,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'dataset': args.dataset,
                'num_clients': args.num_clients,
                'num_rounds': args.num_rounds,
                'seeds': args.seeds,
                'config': vars(args),
            },
            f,
            indent=2,
            default=str,
        )
    print(f'{get_time()} Batch: {batch_name}')
    print(f'Results will be saved to: {batch_dir}')
    all_results = []
    for seed in args.seeds:
        print(f'\n{"############################################################"}')
        print(f'# Running experiments with seed: {seed}')
        print(f'{"############################################################"}\n')
        setup_random_seeds(seed)
        client_trainsets, testset, num_classes, channel, im_size = load_data_partition(
            args.dataset, args.data_path, args.num_clients, alpha=args.alpha, seed=seed
        )
        num_malicious = int(args.num_clients * args.malicious_ratio)
        malicious_ids = set(random.sample(range(args.num_clients), num_malicious))
        print('\n============================================================')
        print('G1: FedAvg Baseline (No Audit, No Attack)')
        print('============================================================')
        clients_g1 = create_clients(
            client_trainsets,
            testset,
            num_classes,
            channel,
            im_size,
            args,
            malicious_ids=None,
            attack_type=None,
        )
        result_g1 = run_experiment_group('g1', args, clients_g1, args.num_rounds, seed)
        all_results.append(result_g1)
        print('\n============================================================')
        print('G2: FedAvg + Audit (No Attack)')
        print('============================================================')
        clients_g2 = create_clients(
            client_trainsets,
            testset,
            num_classes,
            channel,
            im_size,
            args,
            malicious_ids=None,
            attack_type=None,
        )
        result_g2 = run_experiment_group('g2', args, clients_g2, args.num_rounds, seed)
        all_results.append(result_g2)
        print('\n============================================================')
        print('G3: FedAvg + Attack (No Audit)')
        print('============================================================')
        clients_g3 = create_clients(
            client_trainsets,
            testset,
            num_classes,
            channel,
            im_size,
            args,
            malicious_ids=malicious_ids,
            attack_type=args.attack_type,
        )
        result_g3 = run_experiment_group('g3', args, clients_g3, args.num_rounds, seed)
        all_results.append(result_g3)
        print('\n============================================================')
        print('G4: FedAvg + Attack + Audit')
        print('============================================================')
        clients_g4 = create_clients(
            client_trainsets,
            testset,
            num_classes,
            channel,
            im_size,
            args,
            malicious_ids=malicious_ids,
            attack_type=args.attack_type,
        )
        result_g4 = run_experiment_group('g4', args, clients_g4, args.num_rounds, seed)
        all_results.append(result_g4)
    summary_file = batch_dir / args.dataset / 'experiment_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(
            {
                'batch_name': batch_name,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'config': vars(args),
                'results': all_results,
            },
            f,
            indent=2,
            default=str,
        )
    metrics_collector = get_metrics_collector()
    generate_comparison_report(
        all_results, batch_dir / args.dataset, vars(args), metrics_collector
    )
    print(f'\n{get_time()} All experiments complete!')
    print(f'Batch: {batch_name}')
    print(f'Results saved to: {batch_dir / args.dataset}')


def generate_comparison_report(
    results: List[Dict],
    output_dir: Path,
    config: Dict,
    metrics_collector: MetricsCollector,
):
    '''Generate comparison report across experiment groups.

    Args:
        results: List of experiment results
        output_dir: Output directory path
        config: Experiment configuration
        metrics_collector: Metrics collector with all statistics
    '''

    import pandas as pd
    import matplotlib.pyplot as plt

    groups = {'g1': [], 'g2': [], 'g3': [], 'g4': []}
    for result in results:
        groups[result['group']].append(result)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for idx, (group, group_results) in enumerate(groups.items()):
        ax = axes[idx // 2, idx % 2]
        for result in group_results:
            ax.plot(
                result['rounds'],
                result['accuracy_history'],
                alpha=0.7,
                label=f'Seed {result["seed"]}',
            )
        ax.set_xlabel('Round')
        ax.set_ylabel('Accuracy')
        ax.set_title(f'Group {group.upper()}: Accuracy vs Round')
        ax.legend()
        ax.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / 'accuracy_comparison.png', dpi=150)
    plt.close()
    summary_data = []
    for group, group_results in groups.items():
        for result in group_results:
            summary_data.append(
                {
                    'Group': group.upper(),
                    'Seed': result['seed'],
                    'Final Accuracy': result['accuracy_history'][-1],
                    'Final Loss': result['loss_history'][-1],
                    'Avg Acceptance Rate': sum(result.get('acceptance_rate', [1.0]))
                    / max(len(result.get('acceptance_rate', [1.0])), 1),
                }
            )
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(output_dir / 'summary_table.csv', index=False)
    print('\n============================================================')
    print('EXPORTING METRICS FILES')
    print('============================================================')
    metrics_collector.export_evidence_metrics_csv(output_dir / 'evidence_metrics.csv')
    metrics_collector.export_receipt_metrics_csv(output_dir / 'receipt_metrics.csv')
    metrics_collector.export_ledger_gas_csv(output_dir / 'ledger_gas.csv')
    metrics_collector.export_attack_detection_csv(output_dir / 'attack_detection.csv')
    metrics_collector.export_slash_reward_csv(output_dir / 'slash_reward_events.csv')
    metrics_collector.export_time_breakdown_csv(output_dir / 'time_breakdown.csv')
    metrics_collector.export_config_json(output_dir / 'config.json', config)
    metrics_collector.export_environment_txt(output_dir / 'environment.txt')
    metrics_collector.generate_summary_report(output_dir / 'summary_report.json')
    with open(output_dir / 'run_log.txt', 'w') as f:
        f.write('ZK-Audit FL Experiment Log\n')
        f.write(('=' * 50) + '\n')
        f.write(f'Timestamp: {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
        f.write(f'Dataset: {config.get("dataset")}\n')
        f.write(f'Clients: {config.get("num_clients")}\n')
        f.write(f'Rounds: {config.get("num_rounds")}\n')
        f.write(f'Seeds: {config.get("seeds")}\n')
        f.write('\nResults Summary:\n')
        f.write(summary_df.to_string(index=False))
    print('============================================================')
    dataset_name = config.get('dataset', 'MNIST')
    viz_dirs = []
    for seed in config.get('seeds', [0]):
        seed_dir = output_dir / f'seed_{seed}'
        if seed_dir.exists():
            viz_dir = generate_all_visualizations(output_dir, dataset_name, seed)
            if viz_dir:
                viz_dirs.append(viz_dir)
    print('\n============================================================')
    print('EXPERIMENT SUMMARY')
    print('============================================================')
    print(
        summary_df.groupby('Group').agg(
            {'Final Accuracy': ['mean', 'std'], 'Final Loss': ['mean', 'std']}
        )
    )
    print('============================================================')
    print('\nGenerated Files:')
    required_files = [
        'accuracy_g1.csv (g1_metrics.csv)',
        'accuracy_g2.csv (g2_metrics.csv)',
        'accuracy_g3_attack.csv (g3_metrics.csv)',
        'accuracy_g4_attack_audit.csv (g4_metrics.csv)',
        'loss_g1/2/3/4.csv (in metrics files)',
        'evidence_metrics.csv',
        'receipt_metrics.csv',
        'ledger_gas.csv',
        'attack_detection.csv',
        'slash_reward_events.csv',
        'config.json',
        'environment.txt',
        'run_log.txt',
        'accuracy_comparison.png',
        'loss_comparison.png',
        'evidence_overhead.png',
        'gas_overhead_table.png',
        'attack_detection_chart.png',
        'time_breakdown.png',
    ]
    for f in required_files:
        file_exists = False
        if f.endswith('.png'):
            check_path = (
                viz_dir / f
                if 'viz_dir' in locals()
                else output_dir / 'visualizations' / f
            )
            file_exists = check_path.exists()
        elif '(' in f:
            name1 = f.split('(')[0].strip()
            name2 = f.split('(')[-1].replace(')', '').strip()
            file_exists = (output_dir / name1).exists() or (output_dir / name2).exists()
        else:
            file_exists = (output_dir / f).exists()
        exists_mark = '✓' if file_exists else '✗'
        print(f'  {exists_mark} {f}')
    print('============================================================')


def main():
    '''Main entry point.'''

    parser = argparse.ArgumentParser(
        description='ZK-Audit FL - Federated Learning with Blockchain Audit',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='\nExperiment Groups:\n  G1: FedAvg baseline (no audit, no attack)\n  G2: FedAvg + Audit (audit enabled, no attack)\n  G3: FedAvg + Attack (no audit, attack enabled)\n  G4: FedAvg + Attack + Audit (both audit and attack enabled)\n\nExample usage:\n  # Run all experiments\n  python src/main.py --dataset MNIST --num_clients 20 --rounds 30\n  \n  # Run with specific attack\n  python src/main.py --dataset FashionMNIST --attack_type fake_update --malicious_ratio 0.2\n  \n  # Run with real blockchain\n  python src/main.py --use_real_blockchain --blockchain_url http://localhost:8545\n        ',
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default='MNIST',
        choices=['MNIST', 'FashionMNIST', 'CIFAR10'],
        help='Dataset to use',
    )
    parser.add_argument(
        '--data_path', type=str, default='data', help='Path to data directory'
    )
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.5,
        help='Dirichlet alpha for Non-IID partitioning (lower = more Non-IID)',
    )
    parser.add_argument(
        '--model',
        type=str,
        default='MNIST_CNN',
        choices=['MNIST_CNN', 'ConvNet', 'LeNet'],
        help='Model architecture',
    )
    parser.add_argument('--num_clients', type=int, default=20, help='Number of clients')
    parser.add_argument(
        '--num_rounds', type=int, default=30, help='Number of training rounds'
    )
    parser.add_argument(
        '--local_epochs', type=int, default=1, help='Number of local epochs per round'
    )
    parser.add_argument(
        '--batch_size', type=int, default=64, help='Batch size for local training'
    )
    parser.add_argument(
        '--learning_rate', type=float, default=0.01, help='Learning rate'
    )
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum')
    parser.add_argument(
        '--weight_decay', type=float, default=0.001, help='Weight decay'
    )
    parser.add_argument(
        '--device', type=str, default='cpu', help='Device to use (cpu or cuda:N)'
    )
    parser.add_argument(
        '--gpu_ids',
        type=str,
        default='0',
        help='Comma-separated GPU IDs to use (for multi-GPU)',
    )
    parser.add_argument(
        '--num_workers', type=int, default=0, help='Number of DataLoader workers'
    )
    parser.add_argument(
        '--pin_memory', action='store_true', help='Pin memory for DataLoader'
    )
    parser.add_argument(
        '--seeds', type=int, nargs='+', default=[0, 1, 2], help='Random seeds to run'
    )
    parser.add_argument(
        '--attack_type',
        type=str,
        default='fake_update',
        choices=[
            'fake_update',
            'stale_model_replay',
            'random_label',
            'uncommitted_subset',
        ],
        help='Type of attack for malicious clients',
    )
    parser.add_argument(
        '--malicious_ratio',
        type=float,
        default=0.2,
        help='Ratio of malicious clients (0.0 to 1.0)',
    )
    parser.add_argument(
        '--use_real_blockchain',
        action='store_true',
        help='Use real blockchain (requires Hardhat node)',
    )
    parser.add_argument(
        '--blockchain_url',
        type=str,
        default='http://localhost:8545',
        help='Blockchain node URL',
    )
    parser.add_argument(
        '--output_dir', type=str, default='results', help='Output directory for results'
    )
    parser.add_argument(
        '--experiment_name',
        type=str,
        default=None,
        help='Experiment name (default: auto-generated)',
    )
    args = parser.parse_args()
    if args.experiment_name is None:
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        args.experiment_name = f'{args.dataset}_{timestamp}'
    run_all_experiments(args)


if __name__ == '__main__':
    main()
