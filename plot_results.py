#!/usr/bin/env python3
"""
Paper-style Figure Generator for Real EVM Experiment Data
Based on real gas measurements from Ganache blockchain
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Paper style
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# Color scheme (color-blind friendly)
COLORS = {
    'G1': '#0173B2',  # Blue - FedAvg baseline
    'G2': '#029E73',  # Green - FedAvg + Audit
    'G3': '#DE8F05',  # Orange - FedAvg + Attack
}

def load_metrics(result_dir: Path, group: str, seed: int):
    """Load metrics from CSV."""
    # Try both uppercase and lowercase filenames
    paths_to_try = [
        result_dir / f"seed_{seed}" / f"{group}_metrics.csv",  # G1_metrics.csv
        result_dir / f"seed_{seed}" / f"{group.lower()}_metrics.csv",  # g1_metrics.csv
        result_dir.parent / f"seed_{seed}" / f"{group}_metrics.csv",
        result_dir.parent / f"seed_{seed}" / f"{group.lower()}_metrics.csv",
        result_dir / f"{group}_metrics.csv",
        result_dir / f"{group.lower()}_metrics.csv",
    ]
    for csv_file in paths_to_try:
        if csv_file.exists():
            print(f"    Found: {csv_file}")
            return pd.read_csv(csv_file)
    print(f"    Not found: {group}_metrics.csv (tried {len(paths_to_try)} paths)")
    return None

def load_results_json(result_dir: Path, group: str, seed: int):
    """Load results JSON."""
    json_file = result_dir / f"seed_{seed}" / f"{group}_results.json"
    if json_file.exists():
        with open(json_file, 'r') as f:
            return json.load(f)
    return None

def plot_accuracy_curves(result_dir: Path, output_dir: Path):
    """Figure 1: Accuracy vs Round."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    print(f"  Loading data from: {result_dir}")
    data_found = False
    
    for group, color in COLORS.items():
        df = load_metrics(result_dir, group, 0)
        print(f"  {group}: {'Found' if df is not None else 'Not found'}")
        if df is not None:
            print(f"    - Rows: {len(df)}, Rounds: {df['round'].min()}-{df['round'].max()}")
            print(f"    - Acc range: {df['accuracy'].min():.4f} - {df['accuracy'].max():.4f}")
            ax.plot(df['round'], df['accuracy'], 'o-', 
                   label=group, color=color, linewidth=2, markersize=4)
            data_found = True
    
    if not data_found:
        print("  WARNING: No data found for any group!")
    
    ax.set_xlabel('Communication Round')
    ax.set_ylabel('Test Accuracy')
    ax.set_title('Test Accuracy vs Communication Round (Real EVM)')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    if data_found:
        ax.set_ylim([0.7, 1.0])
    
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / 'fig1_accuracy_vs_round.png'
    fig.savefig(png_path, dpi=300)
    fig.savefig(output_dir / 'fig1_accuracy_vs_round.pdf')
    plt.close()
    print(f"[✓] Saved {png_path.name} ({png_path.stat().st_size / 1024:.1f} KB)")

def plot_loss_curves(result_dir: Path, output_dir: Path):
    """Figure 2: Loss vs Round."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for group, color in COLORS.items():
        df = load_metrics(result_dir, group, 0)
        if df is not None:
            ax.plot(df['round'], df['loss'], 's-', 
                   label=group, color=color, linewidth=2, markersize=4)
    
    ax.set_xlabel('Communication Round')
    ax.set_ylabel('Test Loss')
    ax.set_title('Test Loss vs Communication Round (Real EVM)')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_dir / 'fig2_loss_vs_round.png', dpi=300)
    fig.savefig(output_dir / 'fig2_loss_vs_round.pdf')
    plt.close()
    print(f"[✓] Saved fig2_loss_vs_round.png")

def plot_final_accuracy(result_dir: Path, output_dir: Path):
    """Figure 3: Final Accuracy Comparison."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    groups = []
    final_accs = []
    colors_list = []
    
    for group, color in COLORS.items():
        df = load_metrics(result_dir, group, 0)
        if df is not None:
            groups.append(group)
            final_accs.append(df['accuracy'].iloc[-1])
            colors_list.append(color)
    
    bars = ax.bar(groups, final_accs, color=colors_list, alpha=0.8, edgecolor='black')
    
    # Add value labels
    for bar, acc in zip(bars, final_accs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.4f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel('Final Test Accuracy')
    ax.set_title('Final Accuracy Comparison (Real EVM)')
    ax.set_ylim([0.95, 1.0])
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    fig.savefig(output_dir / 'fig3_final_accuracy.png', dpi=300)
    fig.savefig(output_dir / 'fig3_final_accuracy.pdf')
    plt.close()
    print(f"[✓] Saved fig3_final_accuracy.png")

def extract_gas_from_log(log_file: Path):
    """Extract real gas data from log file."""
    gas_data = []
    if log_file.exists():
        with open(log_file, 'r') as f:
            for line in f:
                if '[REAL]' in line and 'Gas:' in line:
                    # Parse: [REAL] Participant X registered, Gas: YYY, Tx: ...
                    try:
                        gas_start = line.find('Gas: ') + 5
                        gas_end = line.find(',', gas_start)
                        gas = int(line[gas_start:gas_end])
                        
                        if 'registered' in line:
                            op = 'register'
                        elif 'proof' in line.lower():
                            op = 'submit_proof'
                        elif 'aggregation' in line.lower():
                            op = 'submit_aggregation'
                        elif 'finalize' in line.lower():
                            op = 'finalize'
                        else:
                            op = 'other'
                        
                        gas_data.append({'operation': op, 'gas': gas})
                    except:
                        pass
    return gas_data

def plot_gas_breakdown(result_dir: Path, output_dir: Path):
    """Figure 4: Real Gas Cost Breakdown."""
    # Extract from log
    log_file = result_dir.parent / 'logs' / 'real_evm_mnist_complete_0621_1641.log'
    gas_data = extract_gas_from_log(log_file)
    
    if not gas_data:
        print("[!] No gas data found in log")
        return
    
    df = pd.DataFrame(gas_data)
    summary = df.groupby('operation')['gas'].agg(['count', 'mean', 'min', 'max']).reset_index()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    operations = summary['operation'].tolist()
    avg_gas = summary['mean'].tolist()
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    bars = ax.bar(operations, avg_gas, color=colors[:len(operations)], 
                  alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add value labels
    for bar, gas in zip(bars, avg_gas):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{gas:.0f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel('Average Gas Used')
    ax.set_xlabel('Blockchain Operation')
    ax.set_title('Real EVM Gas Cost Breakdown (Ganache)')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add note
    total_records = len(gas_data)
    fig.text(0.5, 0.02, f'Based on {total_records} real blockchain transactions',
             ha='center', fontsize=9, style='italic')
    
    plt.tight_layout()
    fig.savefig(output_dir / 'fig4_gas_breakdown.png', dpi=300)
    fig.savefig(output_dir / 'fig4_gas_breakdown.pdf')
    plt.close()
    print(f"[✓] Saved fig4_gas_breakdown.png")
    
    # Save summary table
    summary.to_csv(output_dir / 'table_gas_summary.csv', index=False)
    print(f"[✓] Saved table_gas_summary.csv")

def generate_summary_report(result_dir: Path, output_dir: Path):
    """Generate summary report."""
    report = []
    report.append("# ZK-Audit FL Experiment Summary (Real EVM)\n")
    report.append("## Experiment Configuration\n")
    
    # Load batch info
    batch_file = result_dir.parent / 'batch_info.json'
    if batch_file.exists():
        with open(batch_file, 'r') as f:
            batch_info = json.load(f)
        report.append(f"- Dataset: {batch_info.get('dataset', 'N/A')}")
        report.append(f"- Clients: {batch_info.get('num_clients', 'N/A')}")
        report.append(f"- Rounds: {batch_info.get('num_rounds', 'N/A')}")
        report.append(f"- Seeds: {batch_info.get('seeds', 'N/A')}")
        report.append(f"- Real Blockchain: ✓ Ganache EVM")
    
    report.append("\n## Results Overview\n")
    
    for group in ['G1', 'G2', 'G3']:
        df = load_metrics(result_dir, group, 0)
        if df is not None:
            final_acc = df['accuracy'].iloc[-1]
            final_loss = df['loss'].iloc[-1]
            report.append(f"### {group}")
            report.append(f"- Final Accuracy: {final_acc:.4f}")
            report.append(f"- Final Loss: {final_loss:.6f}")
            report.append(f"- Rounds Completed: {len(df)}")
            report.append("")
    
    report.append("\n## Real Gas Data\n")
    log_file = result_dir.parent / 'logs' / 'real_evm_mnist_complete_0621_1641.log'
    gas_data = extract_gas_from_log(log_file)
    if gas_data:
        report.append(f"- Total blockchain transactions: {len(gas_data)}")
        df = pd.DataFrame(gas_data)
        summary = df.groupby('operation')['gas'].agg(['count', 'mean']).reset_index()
        report.append("- Average gas per operation:")
        for _, row in summary.iterrows():
            report.append(f"  - {row['operation']}: {row['mean']:.0f} gas ({row['count']} txs)")
    else:
        report.append("- No gas data extracted from log")
    
    report.append("\n---\n*Generated from real EVM experiment data*")
    
    with open(output_dir / 'experiment_summary.md', 'w') as f:
        f.write('\n'.join(report))
    print(f"[✓] Saved experiment_summary.md")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_dir', type=str, 
                       default='results/real_evm_mnist_30r/MNIST',
                       help='Result directory')
    parser.add_argument('--output_dir', type=str,
                       default='results/real_evm_mnist_30r/MNIST/figures',
                       help='Output directory for figures')
    args = parser.parse_args()
    
    result_dir = Path(args.result_dir)
    output_dir = Path(args.output_dir)
    
    print("="*60)
    print("Real EVM Data Figure Generator")
    print("="*60)
    print(f"Input:  {result_dir}")
    print(f"Output: {output_dir}")
    print("="*60)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n[1/5] Generating accuracy curves...")
    plot_accuracy_curves(result_dir, output_dir)
    
    print("[2/5] Generating loss curves...")
    plot_loss_curves(result_dir, output_dir)
    
    print("[3/5] Generating final accuracy comparison...")
    plot_final_accuracy(result_dir, output_dir)
    
    print("[4/5] Generating real gas breakdown...")
    plot_gas_breakdown(result_dir, output_dir)
    
    print("[5/5] Generating summary report...")
    generate_summary_report(result_dir, output_dir)
    
    print("\n" + "="*60)
    print("Generation Complete!")
    print("="*60)
    print(f"Figures saved to: {output_dir}")
    print("\nGenerated files:")
    for f in sorted(output_dir.glob('*')):
        print(f"  - {f.name}")

if __name__ == '__main__':
    main()
