'''Visualization utilities for ZK-Audit FL experiments.

Generates all required charts according to the requirements document.
'''

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict

sns.set_style('whitegrid')
sns.set_palette('husl')


def plot_accuracy_curves(
    results_dir: Path,
    g1_data: pd.DataFrame,
    g2_data: pd.DataFrame,
    g3_data: pd.DataFrame,
    g4_data: pd.DataFrame,
    output_path: Path,
):
    '''
    Chart 1: Accuracy vs Round curve for all 4 groups.
    '''

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        g1_data['round'], g1_data['accuracy'], 'o-', label='G1: FedAvg', linewidth=2
    )
    ax.plot(
        g2_data['round'],
        g2_data['accuracy'],
        's-',
        label='G2: FedAvg + Audit',
        linewidth=2,
    )
    ax.plot(
        g3_data['round'],
        g3_data['accuracy'],
        '^-',
        label='G3: FedAvg + Attack',
        linewidth=2,
    )
    ax.plot(
        g4_data['round'],
        g4_data['accuracy'],
        'd-',
        label='G4: FedAvg + Attack + Audit',
        linewidth=2,
    )
    ax.set_xlabel('Round', fontsize=12)
    ax.set_ylabel('Test Accuracy', fontsize=12)
    ax.set_title('Accuracy vs Round Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 1.0])
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print('[Viz] Saved accuracy_comparison.png')


def plot_loss_curves(
    results_dir: Path,
    g1_data: pd.DataFrame,
    g2_data: pd.DataFrame,
    g3_data: pd.DataFrame,
    g4_data: pd.DataFrame,
    output_path: Path,
):
    '''
    Chart 2: Loss vs Round curve for all 4 groups.
    '''

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(g1_data['round'], g1_data['loss'], 'o-', label='G1: FedAvg', linewidth=2)
    ax.plot(
        g2_data['round'], g2_data['loss'], 's-', label='G2: FedAvg + Audit', linewidth=2
    )
    ax.plot(
        g3_data['round'],
        g3_data['loss'],
        '^-',
        label='G3: FedAvg + Attack',
        linewidth=2,
    )
    ax.plot(
        g4_data['round'],
        g4_data['loss'],
        'd-',
        label='G4: FedAvg + Attack + Audit',
        linewidth=2,
    )
    ax.set_xlabel('Round', fontsize=12)
    ax.set_ylabel('Test Loss', fontsize=12)
    ax.set_title('Loss vs Round Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print('[Viz] Saved loss_comparison.png')


def plot_evidence_overhead_bar(evidence_metrics: pd.DataFrame, output_path: Path):
    '''
    Chart 3: Evidence overhead bar chart.
    Shows: sample hash, Merkle root, subset commitment, Bloom insert, Bloom query times.
    '''

    if evidence_metrics.empty:
        print('[Viz] Warning: No evidence metrics data for visualization')
        return
    metrics = {
        'Sample Hash': (
            evidence_metrics['sample_hash_time_ms'].mean()
            if 'sample_hash_time_ms' in evidence_metrics.columns
            else 0
        ),
        'Merkle Root': (
            evidence_metrics['merkle_root_time_ms'].mean()
            if 'merkle_root_time_ms' in evidence_metrics.columns
            else 0
        ),
        'Subset Commit': (
            evidence_metrics['subset_commit_time_ms'].mean()
            if 'subset_commit_time_ms' in evidence_metrics.columns
            else 0
        ),
        'Bloom Insert': (
            evidence_metrics['bloom_insert_time_ms'].mean()
            if 'bloom_insert_time_ms' in evidence_metrics.columns
            else 0
        ),
        'Bloom Query': (
            evidence_metrics['bloom_query_time_ms'].mean()
            if 'bloom_query_time_ms' in evidence_metrics.columns
            else 0
        ),
    }
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    bars = ax.bar(
        metrics.keys(),
        metrics.values(),
        color=colors,
        alpha=0.8,
        edgecolor='black',
        linewidth=1.5,
    )
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f'{height:.2f}ms',
            ha='center',
            va='bottom',
            fontsize=10,
            fontweight='bold',
        )
    ax.set_ylabel('Average Time (ms)', fontsize=12)
    ax.set_title('Data Evidence Generation Overhead', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print('[Viz] Saved evidence_overhead.png')


def plot_gas_overhead_table(gas_metrics: pd.DataFrame, output_path: Path):
    '''
    Chart 4: Gas overhead table/chart.
    '''

    if gas_metrics.empty:
        print('[Viz] Warning: No gas metrics data for visualization')
        return
    summary = (
        gas_metrics.groupby('operation')
        .agg({'gas_used': ['count', 'sum', 'mean'], 'cost_eth': ['sum', 'mean']})
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('tight')
    ax.axis('off')
    table_data = []
    for _, row in summary.iterrows():
        table_data.append(
            [
                row['operation'],
                f'{row[("gas_used", "count")]:.0f}',
                f'{row[("gas_used", "sum")]:.0f}',
                f'{row[("gas_used", "mean")]:.0f}',
                f'{row[("cost_eth", "sum")]:.6f}',
                f'{row[("cost_eth", "mean")]:.9f}',
            ]
        )
    table = ax.table(
        cellText=table_data,
        colLabels=[
            'Operation',
            'Count',
            'Total Gas',
            'Avg Gas',
            'Total ETH',
            'Avg ETH',
        ],
        cellLoc='center',
        loc='center',
        colWidths=[0.25, 0.1, 0.15, 0.15, 0.15, 0.2],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    for i in range(6):
        table[0, i].set_facecolor('#40466e')
        table[0, i].set_text_props(weight='bold', color='white')
    for i in range(1, len(table_data) + 1):
        for j in range(6):
            if i % 2 == 0:
                table[i, j].set_facecolor('#f0f0f0')
    plt.title(
        'Blockchain Gas Consumption Summary', fontsize=14, fontweight='bold', pad=20
    )
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print('[Viz] Saved gas_overhead_table.png')


def plot_attack_detection_table(attack_data: pd.DataFrame, output_path: Path):
    '''
    Chart 5: Attack detection results table.
    '''

    if attack_data.empty:
        print('[Viz] Warning: No attack detection data for visualization')
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(
            0.5,
            0.5,
            'No Attack Detection Data\n(G3 may have been run without attacks)',
            ha='center',
            va='center',
            fontsize=12,
        )
        ax.axis('off')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        return
    summary = {
        'Total Attacks': len(attack_data),
        'Detected': len(attack_data[attack_data['detected'] == True]),
        'Missed': len(attack_data[attack_data['detected'] == False]),
        'Detection Rate': f'{len(attack_data[attack_data["detected"] == True]) / len(attack_data) * 100:.1f}%',
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    labels = ['Detected', 'Missed']
    sizes = [summary['Detected'], summary['Missed']]
    colors = ['#2ecc71', '#e74c3c']
    explode = (0.05, 0)
    ax1.pie(
        sizes,
        explode=explode,
        labels=labels,
        colors=colors,
        autopct='%1.1f%%',
        shadow=True,
        startangle=90,
        textprops={'fontsize': 12, 'weight': 'bold'},
    )
    ax1.set_title(
        f'Attack Detection Rate\n{summary["Detection Rate"]}',
        fontsize=14,
        fontweight='bold',
    )
    ax2.axis('tight')
    ax2.axis('off')
    display_data = attack_data.head(10)[
        ['round_id', 'client_id', 'attack_type', 'detected', 'rejection_reason']
    ].values.tolist()
    table = ax2.table(
        cellText=display_data,
        colLabels=['Round', 'Client', 'Attack Type', 'Detected', 'Reason'],
        cellLoc='center',
        loc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    for i in range(1, min(len(display_data) + 1, 11)):
        detected = display_data[i - 1][3]
        color = '#d5f4e6' if detected else '#fadbd8'
        for j in range(5):
            table[i, j].set_facecolor(color)
    plt.title('Attack Detection Details (First 10)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print('[Viz] Saved attack_detection_chart.png')


def plot_time_breakdown(time_data: pd.DataFrame, output_path: Path):
    '''
    Chart 6: Overall time decomposition.
    Shows: training time, evidence time, receipt time, ledger time.
    '''

    if time_data.empty:
        print('[Viz] Warning: No time breakdown data for visualization')
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    rounds = time_data['round_id'].values
    training = (
        time_data['training_time_s'].values
        if 'training_time_s' in time_data.columns
        else np.zeros(len(rounds))
    )
    evidence = (
        time_data['evidence_time_s'].values
        if 'evidence_time_s' in time_data.columns
        else np.zeros(len(rounds))
    )
    receipt = (
        time_data['receipt_time_s'].values
        if 'receipt_time_s' in time_data.columns
        else np.zeros(len(rounds))
    )
    ledger = (
        time_data['ledger_time_s'].values
        if 'ledger_time_s' in time_data.columns
        else np.zeros(len(rounds))
    )
    width = 0.6
    ax1.bar(rounds, training, width, label='Training', color='#3498db')
    ax1.bar(rounds, evidence, width, bottom=training, label='Evidence', color='#2ecc71')
    ax1.bar(
        rounds,
        receipt,
        width,
        bottom=training + evidence,
        label='Receipt',
        color='#f39c12',
    )
    ax1.bar(
        rounds,
        ledger,
        width,
        bottom=training + evidence + receipt,
        label='Ledger',
        color='#e74c3c',
    )
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('Time (seconds)', fontsize=12)
    ax1.set_title('Time Decomposition by Round', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3, axis='y')
    total_times = {
        'Training': training.sum(),
        'Evidence': evidence.sum(),
        'Receipt': receipt.sum(),
        'Ledger': ledger.sum(),
    }
    colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']
    wedges, texts, autotexts = ax2.pie(
        total_times.values(),
        labels=total_times.keys(),
        colors=colors,
        autopct='%1.1f%%',
        startangle=90,
        textprops={'fontsize': 11, 'weight': 'bold'},
    )
    ax2.set_title('Total Time Distribution', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print('[Viz] Saved time_breakdown.png')


def generate_all_visualizations(dataset_dir: Path, dataset_name: str, seed: int):
    '''
    Generate all 6 required visualizations.

    Args:
        dataset_dir: Path to dataset results directory (e.g., batch_dir/MNIST)
        dataset_name: Name of the dataset
        seed: Random seed number
    '''

    seed_dir = dataset_dir / f'seed_{seed}'
    if not seed_dir.exists():
        print(f'[Viz] Warning: Results directory not found: {seed_dir}')
        return
    try:
        g1_data = pd.read_csv(seed_dir / 'g1_metrics.csv')
        g2_data = pd.read_csv(seed_dir / 'g2_metrics.csv')
        g3_data = pd.read_csv(seed_dir / 'g3_metrics.csv')
        g4_data = pd.read_csv(seed_dir / 'g4_metrics.csv')
    except FileNotFoundError as e:
        print(f'[Viz] Error: Missing metrics file: {e}')
        return
    evidence_metrics = (
        pd.read_csv(dataset_dir / 'evidence_metrics.csv')
        if (dataset_dir / 'evidence_metrics.csv').exists()
        else pd.DataFrame()
    )
    gas_metrics = (
        pd.read_csv(dataset_dir / 'ledger_gas.csv')
        if (dataset_dir / 'ledger_gas.csv').exists()
        else pd.DataFrame()
    )
    attack_data = (
        pd.read_csv(dataset_dir / 'attack_detection.csv')
        if (dataset_dir / 'attack_detection.csv').exists()
        else pd.DataFrame()
    )
    time_data = (
        pd.read_csv(dataset_dir / 'time_breakdown.csv')
        if (dataset_dir / 'time_breakdown.csv').exists()
        else pd.DataFrame()
    )
    viz_dir = seed_dir / 'visualizations'
    viz_dir.mkdir(exist_ok=True)
    print(f'\n{"============================================================"}')
    print(f'Generating Visualizations for {dataset_name} (seed={seed})')
    print('============================================================')
    plot_accuracy_curves(
        dataset_dir,
        g1_data,
        g2_data,
        g3_data,
        g4_data,
        viz_dir / 'accuracy_comparison.png',
    )
    plot_loss_curves(
        dataset_dir, g1_data, g2_data, g3_data, g4_data, viz_dir / 'loss_comparison.png'
    )
    plot_evidence_overhead_bar(evidence_metrics, viz_dir / 'evidence_overhead.png')
    plot_gas_overhead_table(gas_metrics, viz_dir / 'gas_overhead_table.png')
    plot_attack_detection_table(attack_data, viz_dir / 'attack_detection_chart.png')
    plot_time_breakdown(time_data, viz_dir / 'time_breakdown.png')
    print(f'{"============================================================"}')
    print(f'All visualizations saved to: {viz_dir}')
    print('============================================================\n')
    return viz_dir
