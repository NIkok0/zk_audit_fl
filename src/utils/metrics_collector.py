'''Metrics collector for ZK-Audit FL experiments.

Collects and exports all required metrics according to the requirements document.
'''

import json
import time
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
from collections import defaultdict


class MetricsCollector:
    '''Collects comprehensive metrics for experiment analysis.'''

    def __init__(self):
        self.evidence_metrics = {
            'sample_hash_times': [],
            'merkle_root_times': [],
            'subset_commit_times': [],
            'bloom_insert_times': [],
            'bloom_query_times': [],
            'encoding_times': [],
            'evidence_storage_sizes': [],
        }
        self.receipt_metrics = {
            'generation_times': [],
            'verification_times': [],
            'proof_record_times': [],
            'ledger_submission_times': [],
        }
        self.gas_metrics = {
            'register_participant': [],
            'publish_round': [],
            'submit_proof_record': [],
            'submit_aggregation_certificate': [],
            'finalize_round': [],
            'challenge': [],
            'reward': [],
            'slash': [],
        }
        self.attack_detections = []
        self.slash_reward_events = []
        self.training_times = []
        self.evidence_times = []
        self.receipt_times = []
        self.ledger_times = []

    def add_evidence_metric(
        self,
        client_id: int,
        round_id: int,
        sample_hash_time: float,
        merkle_time: float,
        subset_time: float,
        bloom_insert: float,
        bloom_query: float = 0.0,
        storage_size: int = 0,
    ):
        '''Record evidence generation metrics.'''

        self.evidence_metrics['sample_hash_times'].append(
            {
                'client_id': client_id,
                'round_id': round_id,
                'time_ms': sample_hash_time * 1000,
            }
        )
        self.evidence_metrics['merkle_root_times'].append(
            {
                'client_id': client_id,
                'round_id': round_id,
                'time_ms': merkle_time * 1000,
            }
        )
        self.evidence_metrics['subset_commit_times'].append(
            {
                'client_id': client_id,
                'round_id': round_id,
                'time_ms': subset_time * 1000,
            }
        )
        self.evidence_metrics['bloom_insert_times'].append(
            {
                'client_id': client_id,
                'round_id': round_id,
                'time_ms': bloom_insert * 1000,
            }
        )
        self.evidence_metrics['evidence_storage_sizes'].append(
            {'client_id': client_id, 'round_id': round_id, 'size_bytes': storage_size}
        )

    def add_receipt_metric(
        self,
        client_id: int,
        round_id: int,
        gen_time: float,
        verify_time: float = 0,
        proof_record_time: float = 0,
    ):
        '''Record receipt generation metrics.'''

        self.receipt_metrics['generation_times'].append(
            {'client_id': client_id, 'round_id': round_id, 'time_ms': gen_time * 1000}
        )
        self.receipt_metrics['verification_times'].append(
            {
                'client_id': client_id,
                'round_id': round_id,
                'time_ms': verify_time * 1000,
            }
        )
        self.receipt_metrics['proof_record_times'].append(
            {
                'client_id': client_id,
                'round_id': round_id,
                'time_ms': proof_record_time * 1000,
            }
        )

    def add_gas_metric(
        self,
        operation: str,
        gas_used: int,
        cost_eth: float = 0.0,
        round_id: int = None,
        client_id: int = None,
    ):
        '''Record gas consumption.'''

        if operation in self.gas_metrics:
            self.gas_metrics[operation].append(
                {
                    'round_id': round_id,
                    'client_id': client_id,
                    'gas_used': gas_used,
                    'cost_eth': cost_eth,
                    'timestamp': time.time(),
                }
            )

    def add_attack_detection(
        self,
        round_id: int,
        client_id: int,
        attack_type: str,
        detected: bool,
        rejection_reason: str = None,
    ):
        '''Record attack detection event.'''

        self.attack_detections.append(
            {
                'round_id': round_id,
                'client_id': client_id,
                'attack_type': attack_type,
                'detected': detected,
                'rejection_reason': rejection_reason,
                'slashed': detected,
            }
        )

    def add_slash_reward_event(
        self, round_id: int, client_id: int, event_type: str, reason: str = None
    ):
        '''Record reward or slash event.'''

        self.slash_reward_events.append(
            {
                'round_id': round_id,
                'client_id': client_id,
                'event_type': event_type,
                'reason': reason,
                'timestamp': time.time(),
            }
        )

    def add_time_breakdown(
        self,
        round_id: int,
        training_time: float,
        evidence_time: float,
        receipt_time: float,
        ledger_time: float,
    ):
        '''Record time breakdown for each round.'''

        self.training_times.append({'round_id': round_id, 'time_s': training_time})
        self.evidence_times.append({'round_id': round_id, 'time_s': evidence_time})
        self.receipt_times.append({'round_id': round_id, 'time_s': receipt_time})
        self.ledger_times.append({'round_id': round_id, 'time_s': ledger_time})

    def export_evidence_metrics_csv(self, output_path: Path):
        '''Export evidence_metrics.csv.'''

        records = []
        all_pairs = set()
        for metric_list in self.evidence_metrics.values():
            for item in metric_list:
                all_pairs.add((item.get('client_id', 0), item.get('round_id', 0)))
        for client_id, round_id in sorted(all_pairs):
            record = {
                'client_id': client_id,
                'round_id': round_id,
                'sample_hash_time_ms': self._get_metric_value(
                    'sample_hash_times', client_id, round_id
                ),
                'merkle_root_time_ms': self._get_metric_value(
                    'merkle_root_times', client_id, round_id
                ),
                'subset_commit_time_ms': self._get_metric_value(
                    'subset_commit_times', client_id, round_id
                ),
                'bloom_insert_time_ms': self._get_metric_value(
                    'bloom_insert_times', client_id, round_id
                ),
                'bloom_query_time_ms': self._get_metric_value(
                    'bloom_query_times', client_id, round_id, default=0
                ),
                'evidence_storage_size_bytes': self._get_metric_value(
                    'evidence_storage_sizes',
                    client_id,
                    round_id,
                    'size_bytes',
                    default=0,
                ),
            }
            records.append(record)
        df = pd.DataFrame(records)
        df.to_csv(output_path, index=False)
        print(f'[Metrics] Exported evidence_metrics.csv ({len(records)} records)')

    def export_receipt_metrics_csv(self, output_path: Path):
        '''Export receipt_metrics.csv.'''

        records = []
        all_pairs = set()
        for metric_list in self.receipt_metrics.values():
            for item in metric_list:
                all_pairs.add((item.get('client_id', 0), item.get('round_id', 0)))
        for client_id, round_id in sorted(all_pairs):
            record = {
                'client_id': client_id,
                'round_id': round_id,
                'receipt_generation_time_ms': self._get_metric_value(
                    'generation_times', client_id, round_id
                ),
                'receipt_verification_time_ms': self._get_metric_value(
                    'verification_times', client_id, round_id
                ),
                'proof_record_generation_time_ms': self._get_metric_value(
                    'proof_record_times', client_id, round_id
                ),
            }
            records.append(record)
        df = pd.DataFrame(records)
        df.to_csv(output_path, index=False)
        print(f'[Metrics] Exported receipt_metrics.csv ({len(records)} records)')

    def export_ledger_gas_csv(self, output_path: Path):
        '''Export ledger_gas.csv.'''

        records = []
        for operation, metrics_list in self.gas_metrics.items():
            for metric in metrics_list:
                record = {
                    'operation': operation,
                    'round_id': metric.get('round_id'),
                    'client_id': metric.get('client_id'),
                    'gas_used': metric.get('gas_used', 0),
                    'cost_eth': metric.get('cost_eth', 0.0),
                    'timestamp': metric.get('timestamp', 0),
                }
                records.append(record)
        df = pd.DataFrame(records)
        df.to_csv(output_path, index=False)
        summary = (
            df.groupby('operation')
            .agg({'gas_used': ['count', 'sum', 'mean'], 'cost_eth': ['sum', 'mean']})
            .reset_index()
        )
        summary_path = output_path.parent / 'ledger_gas_summary.csv'
        summary.to_csv(summary_path, index=False)
        print(f'[Metrics] Exported ledger_gas.csv ({len(records)} records)')

    def export_attack_detection_csv(self, output_path: Path):
        '''Export attack_detection.csv.'''

        if not self.attack_detections:
            df = pd.DataFrame(
                columns=[
                    'round_id',
                    'client_id',
                    'attack_type',
                    'detected',
                    'rejection_reason',
                    'slashed',
                ]
            )
        else:
            df = pd.DataFrame(self.attack_detections)
        df.to_csv(output_path, index=False)
        print(
            f'[Metrics] Exported attack_detection.csv ({len(self.attack_detections)} records)'
        )

    def export_slash_reward_csv(self, output_path: Path):
        '''Export slash_reward_events.csv.'''

        if not self.slash_reward_events:
            df = pd.DataFrame(
                columns=['round_id', 'client_id', 'event_type', 'reason', 'timestamp']
            )
        else:
            df = pd.DataFrame(self.slash_reward_events)
        df.to_csv(output_path, index=False)
        print(
            f'[Metrics] Exported slash_reward_events.csv ({len(self.slash_reward_events)} records)'
        )

    def export_time_breakdown_csv(self, output_path: Path):
        '''Export time breakdown for visualization.'''

        max_round = max(
            (
                max([t['round_id'] for t in self.training_times])
                if self.training_times
                else 0
            ),
            (
                max([t['round_id'] for t in self.evidence_times])
                if self.evidence_times
                else 0
            ),
            (
                max([t['round_id'] for t in self.receipt_times])
                if self.receipt_times
                else 0
            ),
            max([t['round_id'] for t in self.ledger_times]) if self.ledger_times else 0,
        )
        records = []
        for round_id in range(1, max_round + 1):
            record = {
                'round_id': round_id,
                'training_time_s': self._sum_time_for_round(
                    self.training_times, round_id
                ),
                'evidence_time_s': self._sum_time_for_round(
                    self.evidence_times, round_id
                ),
                'receipt_time_s': self._sum_time_for_round(
                    self.receipt_times, round_id
                ),
                'ledger_time_s': self._sum_time_for_round(self.ledger_times, round_id),
            }
            records.append(record)
        df = pd.DataFrame(records)
        df.to_csv(output_path, index=False)
        print('[Metrics] Exported time_breakdown.csv')

    def _get_metric_value(
        self,
        metric_key: str,
        client_id: int,
        round_id: int,
        value_key: str = 'time_ms',
        default: float = 0,
    ):
        '''Helper to get specific metric value.'''

        for item in self.evidence_metrics.get(metric_key, []):
            if item.get('client_id') == client_id and item.get('round_id') == round_id:
                return item.get(value_key, default)
        return default

    def _sum_time_for_round(self, time_list: List[Dict], round_id: int) -> float:
        '''Sum time for a specific round.'''

        return sum((t['time_s'] for t in time_list if t.get('round_id') == round_id))

    def export_config_json(self, output_path: Path, config: Dict):
        '''Export config.json with all experiment settings.'''

        with open(output_path, 'w') as f:
            json.dump(config, f, indent=2, default=str)
        print('[Metrics] Exported config.json')

    def export_environment_txt(self, output_path: Path):
        '''Export environment.txt with system info.'''

        import platform
        import torch

        lines = [
            'ZK-Audit FL Experiment Environment',
            '==================================================',
            f'Timestamp: {time.strftime("%Y-%m-%d %H:%M:%S")}',
            f'Python: {platform.python_version()}',
            f'OS: {platform.system()} {platform.release()}',
            f'CPU: {platform.processor()}',
            f'PyTorch: {torch.__version__}',
            f'CUDA Available: {torch.cuda.is_available()}',
            f'CUDA Version: {torch.version.cuda if torch.cuda.is_available() else "N/A"}',
            f'Number of GPUs: {torch.cuda.device_count()}',
        ]
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                lines.append(f'GPU {i}: {torch.cuda.get_device_name(i)}')
        with open(output_path, 'w') as f:
            f.write('\n'.join(lines))
        print('[Metrics] Exported environment.txt')

    def generate_summary_report(self, output_path: Path):
        '''Generate comprehensive summary report.'''

        summary = {
            'evidence_metrics_summary': {
                'avg_sample_hash_time_ms': (
                    np.mean(
                        [
                            x['time_ms']
                            for x in self.evidence_metrics['sample_hash_times']
                        ]
                    )
                    if self.evidence_metrics['sample_hash_times']
                    else 0
                ),
                'avg_merkle_time_ms': (
                    np.mean(
                        [
                            x['time_ms']
                            for x in self.evidence_metrics['merkle_root_times']
                        ]
                    )
                    if self.evidence_metrics['merkle_root_times']
                    else 0
                ),
                'avg_subset_commit_time_ms': (
                    np.mean(
                        [
                            x['time_ms']
                            for x in self.evidence_metrics['subset_commit_times']
                        ]
                    )
                    if self.evidence_metrics['subset_commit_times']
                    else 0
                ),
                'avg_bloom_insert_time_ms': (
                    np.mean(
                        [
                            x['time_ms']
                            for x in self.evidence_metrics['bloom_insert_times']
                        ]
                    )
                    if self.evidence_metrics['bloom_insert_times']
                    else 0
                ),
            },
            'attack_detection_summary': {
                'total_attacks_detected': len(
                    [x for x in self.attack_detections if x['detected']]
                ),
                'total_attacks_missed': len(
                    [x for x in self.attack_detections if not x['detected']]
                ),
                'detection_rate': (
                    len([x for x in self.attack_detections if x['detected']])
                    / len(self.attack_detections)
                    if self.attack_detections
                    else 0
                ),
            },
            'gas_summary': {
                op: {
                    'total_gas': sum(x['gas_used'] for x in metrics),
                    'avg_gas': (
                        np.mean([x['gas_used'] for x in metrics]) if metrics else 0
                    ),
                    'count': len(metrics),
                }
                for op, metrics in self.gas_metrics.items()
                if metrics
            },
        }
        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print('[Metrics] Exported summary_report.json')


_metrics_collector = None


def get_metrics_collector() -> MetricsCollector:
    '''Get or create global metrics collector.'''

    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector
