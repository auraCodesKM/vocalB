import logging

# Configured before any other import so library import side effects can't override it.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("vocalwell-backend")

from flask import Flask, request, jsonify, send_from_directory
from werkzeug.exceptions import NotFound
from flask_cors import CORS
import os
import uuid
from model import predict_with_interpretable_probabilities
import db
import time

# model.py writes outputs relative to the working directory; serve from the same places
REPORTS_DIR = os.path.abspath('./reports')
PLOTS_DIR = os.path.abspath('./plots')

app = Flask(__name__)
# Configure CORS to allow requests from your frontend domains
CORS(app, resources={
    r"/*": {
        "origins": [
            "https://vocalwell.vercel.app",
            "http://localhost:3000",
            "http://127.0.0.1:3000"
        ],
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type", "Authorization"]
    }
})

# Create necessary directories
os.makedirs('./temp', exist_ok=True)
os.makedirs('./plots', exist_ok=True)
os.makedirs('./reports', exist_ok=True)
os.makedirs('./data', exist_ok=True)

db.init_db()

@app.route('/', methods=['GET'])
def index():
    return jsonify({
        "status": "running",
        "message": "VocalWell Backend is active",
        "endpoints": {
            "analyze": "/analyze (POST)",
            "analyses": "/analyses (GET)",
            "health": "/health (GET)"
        }
    }), 200

@app.route('/analyze', methods=['POST', 'GET'])
def analyze():
    if request.method == 'POST':
        try:
            if 'audio' not in request.files:
                return jsonify({"error": "No audio file in request"}), 400

            audio_file = request.files['audio']
            if audio_file.filename == '':
                return jsonify({"error": "No file selected"}), 400

            # Save the upload under a unique name, keeping its extension (.wav uploads,
            # browser .webm/.ogg/.m4a recordings); model.py decodes every format with ffmpeg.
            # Unique per request: two analyses in the same second must not overwrite each other's plot/report
            timestamp = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
            ext = os.path.splitext(audio_file.filename)[1].lower()
            ext = ext if ext in ('.wav', '.webm', '.ogg', '.m4a', '.mp4', '.mp3', '.flac') else '.bin'
            temp_path = os.path.join('./temp', f'temp_{timestamp}_{uuid.uuid4().hex[:8]}{ext}')
            audio_file.save(temp_path)

            try:
                # Process audio and get prediction - pass timestamp for consistent naming
                predicted_class_label, risk_level, pdf_buffer, plot_filename = predict_with_interpretable_probabilities(temp_path, timestamp)

                if predicted_class_label is None:
                    raise ValueError("Prediction failed")

                # Save PDF report
                report_filename = f'voice_analysis_report_{timestamp}.pdf'
                report_path = os.path.join('./reports', report_filename)
                with open(report_path, 'wb') as f:
                    f.write(pdf_buffer.getvalue())

                # Create response
                prediction_text = (
                    f"Your voice shows {risk_level} indication of {predicted_class_label}"
                    if predicted_class_label != "Healthy"
                    else "Your voice appears to be healthy"
                )
                result = {
                    "Prediction": prediction_text,
                    "PlotPath": plot_filename,  # Use actual filename from model
                    "ReportPath": report_filename,
                    "Class": predicted_class_label,
                    "RiskLevel": risk_level
                }

                try:
                    db.insert_analysis(
                        filename=audio_file.filename,
                        classification=predicted_class_label,
                        risk_level=risk_level,
                        prediction=prediction_text,
                        report_path=report_filename,
                        plot_path=plot_filename,
                    )
                except Exception as db_err:
                    logger.error(f"Failed to record analysis history: {str(db_err)}")

                return jsonify(result)

            except Exception as e:
                logger.error(f"Processing error: {str(e)}")
                return jsonify({"error": f"Could not process audio file: {str(e)}"}), 400
            finally:
                # Cleanup
                if os.path.exists(temp_path):
                    os.remove(temp_path)

        except Exception as e:
            logger.error(f"Server error: {str(e)}")
            return jsonify({"error": f"Server error: {str(e)}"}), 500

    return jsonify({"error": "Method not allowed"}), 405

@app.route('/report/<path:report_path>', methods=['GET'])
def get_report(report_path):
    try:
        # send_from_directory refuses paths that escape ./reports (e.g. "../app.py")
        download = request.args.get('download', 'false').lower() == 'true'
        return send_from_directory(
            REPORTS_DIR,
            report_path,
            mimetype='application/pdf',
            as_attachment=download,
            download_name='voice_analysis_report.pdf' if download else None,
        )
    except NotFound:
        return jsonify({"error": "Report not found"}), 404
    except Exception as e:
        return jsonify({"error": f"Error retrieving report: {str(e)}"}), 500

@app.route('/plot/<path:plot_path>', methods=['GET'])
def plot(plot_path):
    try:
        # send_from_directory refuses paths that escape ./plots
        return send_from_directory(PLOTS_DIR, plot_path, mimetype='image/png')
    except NotFound:
        return jsonify({"error": "Plot not found"}), 404
    except Exception as e:
        return jsonify({"error": f"Error retrieving plot: {str(e)}"}), 500

@app.route('/analyses', methods=['GET'])
def list_analyses():
    try:
        return jsonify(db.get_analyses()), 200
    except Exception as e:
        logger.error(f"Failed to list analyses: {str(e)}")
        return jsonify({"error": f"Failed to fetch analyses: {str(e)}"}), 500

@app.route('/analyses/<analysis_id>', methods=['GET'])
def get_analysis(analysis_id):
    try:
        record = db.get_analysis(analysis_id)
        if record is None:
            return jsonify({"error": "Analysis not found"}), 404
        return jsonify(record), 200
    except Exception as e:
        logger.error(f"Failed to fetch analysis {analysis_id}: {str(e)}")
        return jsonify({"error": f"Failed to fetch analysis: {str(e)}"}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy"}), 200

@app.route('/ping', methods=['GET'])
def ping():
    return jsonify({"status": "pong"}), 200

# Add CORS headers
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type')
    response.headers.add('Access-Control-Allow-Methods', 'GET,POST')
    return response

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 7860))
    app.run(host='0.0.0.0', port=port, debug=False)
