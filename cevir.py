import tensorflow as tf

model = tf.keras.models.load_model('food_model_final.keras')
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = []  
converter.target_spec.supported_types = [tf.float32]
converter.inference_input_type = tf.float32
converter.inference_output_type = tf.float32

tflite_model = converter.convert()

with open('food_model.tflite', 'wb') as f:
    f.write(tflite_model)

print("YENİ MODEL HAZIR ✅")