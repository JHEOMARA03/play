import joblib
import pandas as pd
from flask import Flask, request, jsonify
from datetime import datetime 
import numpy as np 
import os

# --- CONFIGURACIÓN ---
app = Flask(__name__)
MODEL_PATH = "../play/modelo_ventas_ps4.joblib"
PREPROCESSOR_PATH = "../play/preprocessor.joblib"

try:
    # 1. Cargar el modelo entrenado
    model = joblib.load(MODEL_PATH)
    # 2. Cargar el ColumnTransformer (preprocesador)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    print("Componentes de Machine Learning cargados exitosamente.")
except Exception as e:
    print(f"ERROR: No se pudieron cargar los archivos de ML: {e}")
    model = None
    preprocessor = None

@app.route('/', methods=['GET'])
def home():
    """Ruta de prueba simple para verificar la conexión."""
    return "API de Predicción de Ventas de Videojuegos (PS4) está en ejecución. Usa POST /predict para predecir."

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint principal para la predicción."""
    if not model or not preprocessor:
        return jsonify({"error": "El servidor no tiene los modelos cargados. Contacte al administrador."}), 500

    try:
        # 1. Obtener los datos del cuerpo de la solicitud JSON
        data = request.get_json(force=True)
        # Aseguramos que sea una lista para el DataFrame, incluso si es un solo juego
        if not isinstance(data, list):
            data = [data]
            
        input_df = pd.DataFrame(data)

        # 2. Ingeniería de Características (Debe replicar el Colab)
        # Conversión y extracción de fecha
        input_df['Release_date'] = pd.to_datetime(input_df['Release date[a]'], errors='coerce')
        input_df['Year'] = input_df['Release_date'].dt.year
        input_df['Month'] = input_df['Release_date'].dt.month
        # Conteo de géneros
        input_df['Genres_count'] = input_df['Genre(s)'].apply(lambda x: len(str(x).split(',')))
        
        # 3. Seleccionar las columnas que espera el preprocesador (features originales)
        raw_features = input_df[['Year', 'Month', 'Genres_count', 'Genre(s)', 'Developer(s)', 'Publisher(s)']]
        
        # 4. Transformación de Datos (One-Hot Encoding, etc.)
        processed_data = preprocessor.transform(raw_features)
        
        # Convertir a array denso si es una matriz dispersa
        if hasattr(processed_data, 'toarray'):
            processed_data = processed_data.toarray()

        # 5. Predicción
        predictions = model.predict(processed_data)

        # 6. Formatear la respuesta
        results = []
        for i, pred in enumerate(predictions):
            results.append({
                "game": data[i].get('Game', 'N/A'),
                "estimated_copies_sold_million": round(float(pred), 2)
            })

        return jsonify(results)

    except KeyError as e:
        return jsonify({"error": f"Falta una clave de entrada requerida: {e}. Asegúrate de enviar: 'Game', 'Genre(s)', 'Developer(s)', 'Publisher(s)', y 'Release date[a]'."}), 400
    except Exception as e:
        return jsonify({"error": f"Ocurrió un error interno del servidor: {e}"}), 500

if __name__ == '__main__':
    # Usar el puerto 5000 por defecto para pruebas locales
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
