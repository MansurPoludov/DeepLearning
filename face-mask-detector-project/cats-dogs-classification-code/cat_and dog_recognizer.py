import tkinter as tk
from tkinter import filedialog
from tkinter import *
from PIL import ImageTk, Image
import numpy as np
from keras.models import load_model

# Загружаем модель
model = load_model('model1_catsVSdogs_10epoch.h5')

# Классы для предсказаний
classes = {
    0: 'Это кошка',
    1: 'Это собака',
}

# Инициализация GUI
top = tk.Tk()
top.geometry('800x600')
top.title('Классификация кошек и собак')
top.configure(background='black')

# Метка для результата
label = Label(top, background='#CDCDCD', font=('arial', 15, 'bold'))
sign_image = Label(top)


def prediction_image(file_path):
    """
    Предсказывает класс изображения и показывает результат в процентах
    """
    try:
        # Открываем и подготавливаем изображение
        open_img = Image.open(file_path)
        reshape_image = open_img.resize((128, 128))

        # Преобразуем в массив numpy и нормализуем
        img_arr = np.array(reshape_image) / 255.0
        img_arr = np.expand_dims(img_arr, axis=0)

        # Предсказание
        predictions = model.predict(img_arr, verbose=0)
        predicted_class = np.argmax(predictions[0])

        # Получаем результат и уверенность
        result = classes[predicted_class]
        confidence = predictions[0][predicted_class]

        # КОНВЕРТАЦИЯ В ПРОЦЕНТЫ (умножаем на 100)
        confidence_percent = confidence * 100

        # Выбираем цвет в зависимости от уверенности
        if confidence > 0.8:
            text_color = 'green'  # Высокая уверенность
        elif confidence > 0.6:
            text_color = 'orange'  # Средняя уверенность
        else:
            text_color = 'red'  # Низкая уверенность

        # Отображаем результат с процентами
        display_text = f"{result} (уверенность: {confidence_percent:.1f}%)"
        label.configure(foreground=text_color, text=display_text)
        print(f"✓ Результат: {display_text}")

    except Exception as e:
        label.configure(foreground='red', text=f"Ошибка: {str(e)}")
        print(f"✗ Ошибка при обработке: {e}")


def show_prediction_button(file_path):
    """
    Показывает кнопку для предсказания
    """
    pred_b = Button(top, text="Предсказать",
                    command=lambda: prediction_image(file_path),
                    padx=10, pady=5)
    pred_b.configure(background='white', foreground='blue',
                     font=('arial', 10, 'bold'))
    pred_b.place(relx=0.79, rely=0.46)


def upload_image():
    """
    Загружает изображение и показывает его
    """
    try:
        file_path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )

        if file_path:
            # Загружаем и отображаем изображение
            upload = Image.open(file_path)
            upload.thumbnail((top.winfo_width() / 2.25, top.winfo_height() / 2.25))
            image = ImageTk.PhotoImage(upload)

            sign_image.configure(image=image)
            sign_image.image = image
            label.configure(text='')

            # Показываем кнопку для предсказания
            show_prediction_button(file_path)

            print(f"✓ Изображение загружено: {file_path}")
    except Exception as e:
        print(f"✗ Ошибка при загрузке: {e}")


# Создаем рамку для кнопок
button_frame = Frame(top, background='black')
button_frame.pack(side=BOTTOM, pady=30)

# Кнопка загрузки изображения
upload_b = Button(button_frame, text="📁 Загрузить изображение",
                  command=upload_image, padx=20, pady=10)
upload_b.configure(background='white', foreground='blue',
                   font=('arial', 12, 'bold'))
upload_b.pack()

# Размещаем элементы
sign_image.pack(side=BOTTOM, expand=True, pady=20)
label.pack(side=BOTTOM, expand=True, pady=10)

# Заголовок с рамкой
header_frame = Frame(top, background='black', pady=20)
header_frame.pack()

heading = Label(header_frame, text="🐱 Классификация кошек и собак 🐶",
                font=('arial', 24, 'bold'))
heading.configure(background='black', foreground='white')
heading.pack()

subheading = Label(header_frame, text="Загрузите фото и узнайте, кто на нём",
                   font=('arial', 12))
subheading.configure(background='black', foreground='gray')
subheading.pack()

# Инструкция внизу
instruction = Label(top, text="Нажмите кнопку 'Загрузить изображение', выберите файл, затем нажмите 'Предсказать'",
                    background='black', foreground='gray', font=('arial', 9))
instruction.pack(side=BOTTOM, pady=5)

# Запуск приложения
print("🚀 Программа запущена. Ожидание загрузки изображения...")
top.mainloop()