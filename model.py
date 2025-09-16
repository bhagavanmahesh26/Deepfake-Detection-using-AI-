import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import numpy as np

def build_model():
    import os
    weights_path = 'models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5'
    if os.path.exists(weights_path):
        base_model = MobileNetV2(weights=None, include_top=False, input_shape=(224, 224, 3))
        base_model.load_weights(weights_path)
    else:
        base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    predictions = Dense(1, activation='sigmoid')(x)
    model = Model(inputs=base_model.input, outputs=predictions)

    # Freeze base layers
    for layer in base_model.layers:
        layer.trainable = False

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def load_model(model_path='models/deepfake_detector.h5'):
    try:
        model = tf.keras.models.load_model(model_path)
    except:
        print("Model not found, building new model...")
        model = build_model()
    return model

def predict_deepfake(model, frames):
    predictions = []
    for frame in frames:
        # Preprocess frame
        frame = tf.image.resize(frame, (224, 224))
        frame = tf.keras.applications.mobilenet_v2.preprocess_input(frame)
        frame = np.expand_dims(frame, axis=0)

        pred = model.predict(frame)
        predictions.append(pred[0][0])

    avg_prediction = np.mean(predictions)
    return 'Deepfake' if avg_prediction > 0.5 else 'Real'
