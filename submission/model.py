import pickle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Flatten, Dense

def fit_and_predict(train_x_path: str, train_y_path: str, test_x_path: str) -> list[list[float]]:
    with open(train_x_path, 'rb') as f:
        train_x = pickle.load(f)
    with open(train_y_path, 'rb') as f:
        train_y = pickle.load(f)
    with open(test_x_path, 'rb') as f:
        test_x = pickle.load(f)

    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        Conv2D(64, (3, 3), activation='relu'),
        Flatten(),
        Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    train_x = train_x.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    test_x = test_x.reshape(-1, 28, 28, 1).astype('float32') / 255.0

    model.fit(train_x, train_y, epochs=10)

    predictions = model.predict(test_x)
    return predictions.tolist()