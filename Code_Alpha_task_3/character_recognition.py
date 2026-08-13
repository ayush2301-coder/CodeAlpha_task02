import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from emnist import extract_training_samples, extract_test_samples

def load_and_preprocess_data():
    print("Loading EMNIST Letters dataset...")
    # 'letters' split mein 1 se 26 tak classes hoti hain (A-Z)
    x_train, y_train = extract_training_samples('letters')
    x_test, y_test = extract_test_samples('letters')

    # Data Normalization: 0-255 pixels ko 0-1 range mein convert karna
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # CNN ke liye data reshape karna (Adding channel dimension for grayscale)
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    # Labels ko 0-25 set karna (Kyunki labels 1-26 aate hain)
    y_train = y_train - 1
    y_test = y_test - 1

    return (x_train, y_train), (x_test, y_test)

def build_cnn_model(input_shape=(28, 28, 1), num_classes=26):
    print("Building CNN Model architecture...")
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25), # Dropout over-fitting ko rokne ke liye
        
        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Classification Head
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax') # 26 Alphabets
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    # 1. Data Setup
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_data()
    
    # 2. Model Creation
    model = build_cnn_model()
    model.summary()
    
    # 3. Training
    print("Starting model training...")
    # Batch size 128 aur 5 epochs task show karne ke liye kaafi hain
    history = model.fit(x_train, y_train, 
                        epochs=5, 
                        batch_size=128,
                        validation_split=0.1, 
                        verbose=1)
    
    # 4. Evaluation
    print("\nEvaluating model on test data...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    
    # 5. Visualization (Optional - Sirf test karne ke liye)
    # Character map banate hain jisse output samajh aaye
    char_map = {i: chr(i + 65) for i in range(26)} # 0 -> A, 1 -> B ...
    
    predictions = model.predict(x_test[:1])
    predicted_label = np.argmax(predictions[0])
    
    plt.imshow(x_test[0].reshape(28, 28), cmap='gray')
    plt.title(f"Predicted: {char_map[predicted_label]}, Actual: {char_map[y_test[0]]}")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    main()