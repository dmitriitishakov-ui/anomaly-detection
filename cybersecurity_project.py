import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

# Упрощённая функция создания модели
def create_model(input_shape, num_classes):
    model = Sequential()
    model.add(LSTM(64, input_shape=input_shape, return_sequences=False))  # Один LSTM-слой
    model.add(Dropout(0.3))
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    try:
        # Загрузка данных
        data = pd.read_csv('CICIDS2017.csv')
        print("Первые 5 строк данных:")
        print(data.head())

        # Уменьшение размера данных для демонстрации
        data = data.sample(frac=0.1, random_state=42) 
        print(f"Количество образцов после уменьшения: {len(data)}")

        # Удаление нечисловых столбцов
        data_numeric = data.select_dtypes(include=[np.number])

        # Проверка на бесконечные значения
        print("Количество бесконечных значений в данных:", np.isinf(data_numeric).sum().sum())

        # Удаление строк с бесконечными значениями
        data_numeric = data_numeric.replace([np.inf, -np.inf], np.nan)  
        data_numeric = data_numeric.dropna()  

        # Обновление исходных данных
        data = data.loc[data_numeric.index]

        # Очистка данных
        data = data.drop_duplicates()
        data = data.dropna()

        # Проверка количества образцов после очистки
        print(f"Количество образцов после очистки: {len(data)}")

        
        X = data.drop('Label', axis=1)  
        y = data['Label']  

        # Преобразование строковых меток в числовые
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)

        # Разделение данных
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Проверка классов в обучающей и тестовой выборках
        print(f"Классы в обучающей выборке: {np.unique(y_train)}")
        print(f"Классы в тестовой выборке: {np.unique(y_test)}")

        # Нормализация данных
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Балансировка классов с уменьшенным n_neighbors
        try:
            smote = SMOTE(random_state=42, k_neighbors=2)  
            X_train, y_train = smote.fit_resample(X_train, y_train)
        except ValueError as e:
            print(f"Ошибка при применении SMOTE: {e}")
            print("Используем RandomOverSampler вместо SMOTE.")
            ros = RandomOverSampler(random_state=42)
            X_train, y_train = ros.fit_resample(X_train, y_train)

        # Преобразование данных для LSTM
        X_train = np.reshape(X_train, (X_train.shape[0], 1, X_train.shape[1]))
        X_test = np.reshape(X_test, (X_test.shape[0], 1, X_test.shape[1]))

        # Создание и обучение модели
        model = create_model(input_shape=(X_train.shape[1], X_train.shape[2]), num_classes=len(label_encoder.classes_))

        # Ранняя остановка
        early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True, verbose=1)

        # Обучение модели
        history = model.fit(
            X_train, y_train,
            epochs=10,  
            batch_size=32,
            validation_data=(X_test, y_test),
            callbacks=[early_stopping],
            verbose=1
        )

        # Оценка точности
        loss, accuracy = model.evaluate(X_test, y_test)
        print(f'Test Accuracy: {accuracy:.2f}')

        # Оценка производительности
        y_pred = model.predict(X_test)
        y_pred = np.argmax(y_pred, axis=1)

        # Фильтрация меток для отчёта по классификации
        unique_classes = np.unique(y_test)
        target_names = [label_encoder.classes_[i] for i in unique_classes]

        # Вывод отчета по классификации
        print("Отчёт по классификации:")
        print(classification_report(y_test, y_pred, target_names=target_names, labels=unique_classes))

        # Матрица ошибок
        cm = confusion_matrix(y_test, y_pred, labels=unique_classes)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
        disp.plot()
        plt.title("Матрица ошибок")
        plt.show()

        # Графики обучения
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title("График потерь")
        plt.legend()
        plt.show()

    except Exception as e:
        print(f"Произошла ошибка: {e}")

if __name__ == "__main__":
    main()