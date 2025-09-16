from src.model import build_model

if __name__ == "__main__":
    model = build_model()
    model.save('models/deepfake_detector.h5')
    print("Model built and saved to models/deepfake_detector.h5")
