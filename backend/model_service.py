import json
import os
import sys
from collections import Counter
from pathlib import Path
import numpy as np

# Ensure root package imports work when running from backend/
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from realtime_inference import ZeroDayDetector


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / 'training_results' / 'models'
DATA_DIR = BASE_DIR / 'training_results' / 'data' / 'processed' / 'cicids'


class ModelService:
    RESERVED_META_KEYS = {
        'metadata', 'domain', 'host', 'hostname', 'url',
        'source_ip', 'src_ip', 'destination_ip', 'dst_ip',
        'protocol', 'timestamp', 'source_port', 'dest_port'
    }

    def __init__(self, models_dir=None, data_dir=None):
        self.models_dir = Path(models_dir or MODELS_DIR)
        self.data_dir = Path(data_dir or DATA_DIR)
        self.detector = ZeroDayDetector(
            models_dir=str(self.models_dir),
            data_dir=str(self.data_dir)
        )
        self.loaded = False
        self.metadata = {
            'models_dir': str(self.models_dir),
            'data_dir': str(self.data_dir),
            'loaded': False,
            'feature_count': None,
            'attack_classes': [],
            'feature_names': [],
            'has_autoencoder': False,
            'has_xgboost': False,
        }

    def load_models(self):
        if self.loaded:
            return
        self.detector.load_models()
        self.loaded = True
        self.metadata['loaded'] = True
        self.metadata['has_autoencoder'] = self.detector.autoencoder is not None and self.detector.threshold is not None
        self.metadata['has_xgboost'] = self.detector.xgboost_model is not None
        if self.detector.feature_names is not None:
            self.metadata['feature_names'] = list(self.detector.feature_names)
            self.metadata['feature_count'] = len(self.detector.feature_names)
        else:
            self.metadata['feature_names'] = []
        if self.detector.label_encoder is not None:
            self.metadata['attack_classes'] = list(self.detector.label_encoder.classes_)

    def status(self):
        return self.metadata

    def _extract_metadata_and_features(self, payload):
        if isinstance(payload, str):
            payload = json.loads(payload)

        metadata = {}
        feature_payload = payload

        if isinstance(payload, dict):
            if 'metadata' in payload and isinstance(payload['metadata'], dict):
                metadata.update(payload['metadata'])

            for key in self.RESERVED_META_KEYS:
                if key in payload and key != 'metadata':
                    metadata[key] = payload[key]

            if 'feature_dict' in payload and isinstance(payload['feature_dict'], dict):
                feature_payload = payload['feature_dict']
            elif 'features' in payload and isinstance(payload['features'], list):
                feature_payload = payload['features']
            elif 'feature_vector' in payload and isinstance(payload['feature_vector'], list):
                feature_payload = payload['feature_vector']
            else:
                # Remove metadata fields and preserve numeric feature entries
                feature_payload = {
                    key: value
                    for key, value in payload.items()
                    if key not in self.RESERVED_META_KEYS and key != 'metadata'
                }

        if isinstance(feature_payload, dict):
            # If the payload is a feature dictionary, cast numeric values
            return {
                key: float(value)
                for key, value in feature_payload.items()
                if isinstance(value, (int, float))
            }, metadata

        if isinstance(feature_payload, list):
            if self.detector.feature_names:
                feature_names = self.detector.feature_names
            else:
                feature_names = [f'feature_{i}' for i in range(len(feature_payload))]
            return {name: float(value) for name, value in zip(feature_names, feature_payload)}, metadata

        raise ValueError('Payload must be a feature dictionary or a list of feature values.')

    def _matches_filter(self, metadata, result, filter_cfg):
        if not filter_cfg or not isinstance(filter_cfg, dict):
            return False

        def compare(field_value, expected):
            if field_value is None or expected is None:
                return False
            return str(expected).lower() in str(field_value).lower()

        for key, expected in filter_cfg.items():
            if expected is None:
                continue
            key_lower = key.lower()
            if key_lower in {'domain', 'host', 'hostname', 'url'}:
                if compare(metadata.get('domain'), expected) or compare(metadata.get('host'), expected) or compare(metadata.get('hostname'), expected) or compare(metadata.get('url'), expected):
                    return True
            elif key_lower in {'source_ip', 'src_ip'}:
                if compare(metadata.get('source_ip'), expected) or compare(metadata.get('src_ip'), expected):
                    return True
            elif key_lower in {'destination_ip', 'dst_ip'}:
                if compare(metadata.get('destination_ip'), expected) or compare(metadata.get('dst_ip'), expected):
                    return True
            elif key_lower == 'attack_class' and result is not None:
                if compare(result.get('attack_class'), expected):
                    return True
            elif key_lower == 'anomaly_only' and isinstance(expected, bool) and result is not None:
                if expected and result.get('is_anomaly'):
                    return True
        return False

    def _build_alert(self, result, metadata, filter_cfg=None):
        alert_level = 'NONE'
        reasons = []
        filter_match = self._matches_filter(metadata, result, filter_cfg)

        if result.get('attack_class') != 'BENIGN':
            alert_level = 'HIGH' if result.get('confidence', 0.0) >= 0.8 else 'MEDIUM'
            reasons.append('Detected attack')

        if result.get('is_anomaly') and alert_level == 'NONE':
            alert_level = 'MEDIUM'
            reasons.append('Anomaly detected')

        if filter_match:
            if alert_level == 'NONE':
                alert_level = 'LOW'
            reasons.append('Monitored target matched')

        return {
            'alert_level': alert_level,
            'alert_reason': '; '.join(reasons) if reasons else 'No alert',
            'filter_match': filter_match
        }

    def _build_result(self, raw_result, metadata, filter_cfg=None):
        enriched = {
            'is_anomaly': raw_result.get('is_anomaly', False),
            'reconstruction_error': raw_result.get('reconstruction_error'),
            'attack_class': raw_result.get('attack_class'),
            'attack_class_id': raw_result.get('attack_class_id'),
            'confidence': raw_result.get('confidence'),
            'metadata': metadata,
        }
        alert_info = self._build_alert(raw_result, metadata, filter_cfg)
        enriched.update(alert_info)
        return enriched

    def _build_batch_analytics(self, results, filter_cfg=None):
        total = len(results)
        attacks = [r for r in results if r['attack_class'] != 'BENIGN']
        anomalies = [r for r in results if r['is_anomaly']]
        alerts = [r for r in results if r['alert_level'] != 'NONE']

        class_counts = Counter(r['attack_class'] for r in results)
        top_domains = Counter(
            r['metadata'].get('domain') or r['metadata'].get('host') or r['metadata'].get('url')
            for r in results
            if r['metadata'].get('domain') or r['metadata'].get('host') or r['metadata'].get('url')
        )
        top_src = Counter(
            r['metadata'].get('src_ip') or r['metadata'].get('source_ip')
            for r in results
            if r['metadata'].get('src_ip') or r['metadata'].get('source_ip')
        )
        top_dst = Counter(
            r['metadata'].get('dst_ip') or r['metadata'].get('destination_ip')
            for r in results
            if r['metadata'].get('dst_ip') or r['metadata'].get('destination_ip')
        )

        return {
            'total_samples': total,
            'attack_count': len(attacks),
            'anomaly_count': len(anomalies),
            'alert_count': len(alerts),
            'anomaly_rate': round(100.0 * len(anomalies) / total, 2) if total else 0.0,
            'attack_distribution': [
                {'attack_class': cls, 'count': count, 'percent': round(100.0 * count / total, 2)}
                for cls, count in class_counts.most_common()
            ],
            'top_domains': [{'domain': name, 'count': count} for name, count in top_domains.most_common(6)],
            'top_source_ips': [{'ip': ip, 'count': count} for ip, count in top_src.most_common(6)],
            'top_destination_ips': [{'ip': ip, 'count': count} for ip, count in top_dst.most_common(6)],
            'average_confidence': round(float(sum(r['confidence'] for r in results) / total), 4) if total else 0.0,
            'alerts': alerts[:25],
            'filter_active': bool(filter_cfg),
            'filter_terms': filter_cfg or {},
        }

    def predict_single(self, payload):
        if not self.loaded:
            self.load_models()

        feature_dict, metadata = self._extract_metadata_and_features(payload)
        raw_result = self.detector.predict_single(feature_dict)
        return self._build_result(raw_result, metadata)

    def predict_batch(self, payloads):
        if not self.loaded:
            self.load_models()

        filter_cfg = None
        if isinstance(payloads, dict) and 'filter' in payloads:
            filter_cfg = payloads.get('filter')

        if isinstance(payloads, dict) and 'samples' in payloads:
            payloads = payloads['samples']

        if not isinstance(payloads, list):
            raise ValueError('Batch payload must be a list of feature dictionaries or feature lists.')

        raw_feature_rows = []
        metadatas = []
        for row in payloads:
            feature_dict, metadata = self._extract_metadata_and_features(row)
            raw_feature_rows.append(feature_dict)
            metadatas.append(metadata)

        if self.detector.feature_names:
            feature_names = self.detector.feature_names
        else:
            feature_names = sorted({
                key for row in raw_feature_rows for key in row.keys()
            })

        matrix = np.array([
            [row.get(name, 0.0) for name in feature_names]
            for row in raw_feature_rows
        ], dtype=np.float32)
        matrix_scaled = self.detector.scaler.transform(matrix)

        raw_results = self.detector.predict_batch(matrix_scaled)
        results = []
        for raw, metadata in zip(raw_results, metadatas):
            results.append(self._build_result(raw, metadata, filter_cfg=filter_cfg))

        analytics = self._build_batch_analytics(results, filter_cfg=filter_cfg)
        return results, analytics
