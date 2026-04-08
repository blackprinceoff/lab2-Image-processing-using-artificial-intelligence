# train.py

import numpy as np
import matplotlib.pyplot as plt
import json
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Dense,
                                      Flatten, Dropout, BatchNormalization, Input)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# 1. Завантаження та підготовка даних
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Нормалізація та зміна розмірності для CNN
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test  = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

# Перетворення міток в категоріальний формат (one-hot encoding)
y_train_cat = to_categorical(y_train, 10)
y_test_cat  = to_categorical(y_test, 10)

# Розділення навчальної вибірки на навчальну та валідаційну
from sklearn.model_selection import train_test_split
x_tr, x_val, y_tr, y_val = train_test_split(
    x_train, y_train_cat, test_size=0.15, random_state=42
)

print(f"Розмір навчальної вибірки: {x_tr.shape[0]}")
print(f"Розмір валідаційної вибірки: {x_val.shape[0]}")
print(f"Розмір тестової вибірки: {x_test.shape[0]}")

# 2. Аугментація даних для покращення генералізації моделі
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.15,
    shear_range=0.1,
    fill_mode='nearest'
)
datagen.fit(x_tr)

# Візуалізація прикладів аугментації
fig, axes = plt.subplots(2, 8, figsize=(16, 4))
fig.suptitle("Приклади аугментації даних", fontsize=14)
for row, start_index in enumerate([0, 5]):
    sample_img = x_tr[start_index:start_index+1]
    axes[row][0].imshow(sample_img[0].squeeze(), cmap='gray')
    axes[row][0].set_title("Оригінал")
    axes[row][0].axis('off')
    for i in range(1, 8):
        aug = datagen.flow(sample_img, batch_size=1)
        axes[row][i].imshow(next(aug)[0].squeeze(), cmap='gray')
        axes[row][i].set_title(f"Варіант {i}")
        axes[row][i].axis('off')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("augmentation_examples.png", dpi=150)
plt.show()

# 3. Архітектура згорткової нейронної мережі (CNN)
model = Sequential([
    Input(shape=(28, 28, 1)),

    # Згортковий блок 1
    Conv2D(32, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(32, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    # Згортковий блок 2
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    # Згортковий блок 3
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    Dropout(0.25),

    # Повнозв'язні шари для класифікації
    Flatten(),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(10, activation='softmax') # Вихідний шар з 10 класами
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# 4. Налаштування callback'ів для навчання
callbacks = [
    # Зупинка навчання, якщо точність на валідації не покращується протягом 7 епох
    EarlyStopping(
        monitor='val_accuracy',
        patience=7,
        restore_best_weights=True,
        verbose=1
    ),
    # Зменшення швидкості навчання, якщо втрати на валідації не зменшуються
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]

# 5. Навчання моделі
print("\nПочаток навчання моделі...")
history = model.fit(
    datagen.flow(x_tr, y_tr, batch_size=128),
    epochs=50, # Максимальна кількість епох
    steps_per_epoch=len(x_tr) // 128,
    validation_data=(x_val, y_val),
    callbacks=callbacks,
    verbose=1
)
print("Навчання завершено.")

# 6. Збереження моделі та історії навчання
model.save("mnist_model.keras")
print("Модель збережена у файл 'mnist_model.keras'")

hist_dict = {key: [float(v) for v in vals] for key, vals in history.history.items()}
with open("training_history.json", "w") as f:
    json.dump(hist_dict, f)
print("Історія навчання збережена у файл 'training_history.json'")

# 7. Оцінка продуктивності моделі на тестових даних
test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)

print(f"\nТочність на тестовій вибірці: {test_acc*100:.2f}%")
print(f"Втрати на тестовій вибірці: {test_loss:.4f}")

print("\nЗвіт по класифікації:")
print(classification_report(y_test, y_pred, target_names=[f"Цифра {i}" for i in range(10)]))

# 8. Візуалізація результатів
# Графіки точності та втрат
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
epochs_range = range(1, len(history.history['accuracy']) + 1)

axes[0].plot(epochs_range, history.history['accuracy'], 'b-o', label='Навчальна точність')
axes[0].plot(epochs_range, history.history['val_accuracy'], 'r-s', label='Валідаційна точність')
axes[0].set_title('Графік точності')
axes[0].set_xlabel('Епоха')
axes[0].set_ylabel('Точність')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs_range, history.history['loss'], 'b-o', label='Навчальні втрати')
axes[1].plot(epochs_range, history.history['val_loss'], 'r-s', label='Валідаційні втрати')
axes[1].set_title('Графік втрат')
axes[1].set_xlabel('Епоха')
axes[1].set_ylabel('Втрати')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
plt.show()

# Матриця плутанини
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10))
ax.set_xlabel('Передбачене значення')
ax.set_ylabel('Справжнє значення')
ax.set_title(f'Матриця плутанини (точність {test_acc*100:.2f}%)')
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

# Точність по кожному класу
per_class = cm.diagonal() / cm.sum(axis=1)
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(range(10), per_class*100, color=plt.cm.tab10(np.arange(10)))
ax.bar_label(bars, fmt='%.1f%%')
ax.set_xlabel('Цифра')
ax.set_ylabel('Точність (%)')
ax.set_title('Точність по кожній цифрі')
ax.set_ylim([95, 100.5])
ax.set_xticks(range(10))
ax.axhline(y=test_acc*100, color='r', linestyle='--', label=f'Середня точність: {test_acc*100:.2f}%')
ax.legend()
plt.tight_layout()
plt.savefig("per_class_accuracy.png", dpi=150)
plt.show()
