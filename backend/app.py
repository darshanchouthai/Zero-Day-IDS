from pathlib import Path
from flask import Flask, jsonify, request
from flask_cors import CORS

from model_service import ModelService

app = Flask(__name__)
CORS(app)

service = ModelService()

try:
    service.load_models()
except Exception as exc:
    print(f"[WARNING] Could not load models at startup: {exc}")


@app.route('/api/status', methods=['GET'])
def status():
    return jsonify(service.status())


@app.route('/api/metadata', methods=['GET'])
def metadata():
    return jsonify({
        'feature_count': service.metadata.get('feature_count'),
        'attack_classes': service.metadata.get('attack_classes'),
        'feature_names': service.metadata.get('feature_names')[:200],
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    payload = request.get_json(force=True, silent=True)
    if payload is None:
        return jsonify({'error': 'Request body must be valid JSON.'}), 400

    try:
        result = service.predict_single(payload)
        return jsonify({'success': True, 'prediction': result})
    except Exception as exc:
        return jsonify({'success': False, 'error': str(exc)}), 400


@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    payload = request.get_json(force=True, silent=True)
    if payload is None:
        return jsonify({'error': 'Request body must be valid JSON.'}), 400

    try:
        results, analytics = service.predict_batch(payload)
        return jsonify({'success': True, 'predictions': results, 'analytics': analytics})
    except Exception as exc:
        return jsonify({'success': False, 'error': str(exc)}), 400


@app.route('/api/monitor', methods=['POST'])
def monitor():
    payload = request.get_json(force=True, silent=True)
    if payload is None:
        return jsonify({'error': 'Request body must be valid JSON.'}), 400

    try:
        results, analytics = service.predict_batch(payload)
        return jsonify({'success': True, 'monitor': True, 'predictions': results, 'analytics': analytics})
    except Exception as exc:
        return jsonify({'success': False, 'error': str(exc)}), 400


@app.route('/api/health', methods=['GET'])
def health():
    status = service.status()
    return jsonify({'healthy': status.get('loaded', False)})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
