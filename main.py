"""
MNIST рисовалка с живым предсказанием.

Читает weights.bin, сохранённый Fortran-программой (main.f90), и делает
инференс прямо в Python через numpy — без необходимости пересобирать
и запускать Fortran-предиктор каждый раз.

Зависимости: numpy, Pillow, tkinter
    pip install numpy pillow
    (tkinter обычно уже в системном Python; на Ubuntu при необходимости:
     sudo apt install python3-tk)

Запуск:
    python3 mnist_draw.py
"""

import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image, ImageDraw

WEIGHTS_FILE = "weights.bin"

INPUT_SIZE = 784
HIDDEN1_SIZE = 32
HIDDEN2_SIZE = 32
OUTPUT_SIZE = 10

CANVAS_SIZE = 280   # 280x280 холст на экране
GRID = 28           # 28x28 - целевое разрешение MNIST
SCALE = CANVAS_SIZE // GRID


def load_weights(path):
    """
    Веса были записаны Fortran-ом через access='stream', form='unformatted',
    подряд, без разделителей записей, в порядке:
        W_i_h1 (32, 784), W_h1_h2 (32, 32), W_h2_o (10, 32),
        b_i_h1 (scalar), b_h1_h2 (scalar), b_h2_o (scalar)

    Fortran real по умолчанию - 4 байта (float32).
    Fortran хранит массивы в column-major порядке, поэтому при чтении
    плоского массива в numpy нужно делать reshape(..., order='F'),
    чтобы получить ту же матрицу, что была в Fortran.
    """
    with open(path, "rb") as f:
        raw = f.read()

    offset = 0

    def read_array(shape):
        nonlocal offset
        count = int(np.prod(shape))
        n_bytes = count * 4
        arr = np.frombuffer(raw, dtype="<f4", count=count, offset=offset)
        offset += n_bytes
        # Fortran column-major -> reshape с order='F'
        return arr.reshape(shape, order="F").astype(np.float64)

    def read_scalar():
        nonlocal offset
        val = np.frombuffer(raw, dtype="<f4", count=1, offset=offset)[0]
        offset += 4
        return float(val)

    W_i_h1 = read_array((HIDDEN1_SIZE, INPUT_SIZE))
    W_h1_h2 = read_array((HIDDEN2_SIZE, HIDDEN1_SIZE))
    W_h2_o = read_array((OUTPUT_SIZE, HIDDEN2_SIZE))
    b_i_h1 = read_scalar()
    b_h1_h2 = read_scalar()
    b_h2_o = read_scalar()

    return W_i_h1, W_h1_h2, W_h2_o, b_i_h1, b_h1_h2, b_h2_o


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


class DigitPredictor:
    """Инкапсулирует forward pass, идентичный Fortran-версии сети."""

    def __init__(self, weights_path):
        (self.W_i_h1, self.W_h1_h2, self.W_h2_o,
         self.b_i_h1, self.b_h1_h2, self.b_h2_o) = load_weights(weights_path)

    def predict(self, x_784):
        h1 = sigmoid(self.W_i_h1 @ x_784 + self.b_i_h1)
        h2 = sigmoid(self.W_h1_h2 @ h1 + self.b_h1_h2)
        out = softmax(self.W_h2_o @ h2 + self.b_h2_o)
        return out


class App:
    def __init__(self, root):
        self.root = root
        root.title("MNIST рисовалка — живое предсказание")

        try:
            self.model = DigitPredictor(WEIGHTS_FILE)
            self.model_loaded = True
        except FileNotFoundError:
            self.model = None
            self.model_loaded = False

        main_frame = tk.Frame(root, bg="#1e1e1e")
        main_frame.pack(padx=10, pady=10)

        # Холст для рисования
        self.canvas = tk.Canvas(main_frame, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                 bg="black", cursor="crosshair", highlightthickness=2,
                                 highlightbackground="#666")
        self.canvas.grid(row=0, column=0, rowspan=6, padx=(0, 15))

        # PIL-изображение в памяти, синхронизированное с тем, что рисуем
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw_ctx = ImageDraw.Draw(self.image)

        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)

        # Панель управления справа
        tk.Label(main_frame, text="Толщина кисти:", bg="#1e1e1e", fg="#ddd").grid(
            row=0, column=1, sticky="w")
        self.brush_size = tk.IntVar(value=10)
        ttk.Scale(main_frame, from_=4, to=20, variable=self.brush_size,
                  orient="horizontal").grid(row=1, column=1, sticky="ew")

        tk.Button(main_frame, text="Очистить", command=self.clear).grid(
            row=2, column=1, sticky="ew", pady=5)

        self.result_label = tk.Label(
            main_frame, text="Рисуй цифру...", bg="#1e1e1e", fg="#0f0",
            font=("monospace", 20, "bold"))
        self.result_label.grid(row=3, column=1, sticky="w", pady=10)

        self.probs_text = tk.Text(main_frame, width=28, height=12, bg="#111",
                                   fg="#0f0", font=("monospace", 11))
        self.probs_text.grid(row=4, column=1, sticky="nsew")

        if not self.model_loaded:
            self.result_label.config(
                text="weights.bin не найден!", fg="red")
            self.probs_text.insert(
                "1.0", "Сначала запусти обучение (./mnist_nn),\n"
                       "чтобы получить файл weights.bin\n"
                       "в этой же папке.")

        self.last_x, self.last_y = None, None
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

    def paint(self, event):
        r = self.brush_size.get()
        x, y = event.x, event.y

        # Рисуем и на видимом Canvas, и в скрытом PIL-изображении (для даунсемплинга)
        self.canvas.create_oval(x - r, y - r, x + r, y + r,
                                 fill="white", outline="white")
        self.draw_ctx.ellipse([x - r, y - r, x + r, y + r], fill=255)

        self.update_prediction()

    def on_release(self, event):
        self.update_prediction()

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw_ctx = ImageDraw.Draw(self.image)
        self.result_label.config(text="Рисуй цифру...", fg="#0f0")
        self.probs_text.delete("1.0", "end")

    def get_input_vector(self):
        """
        Приводим рисунок к тому же виду, что и оригинальные MNIST-цифры:
        1. Обрезаем по bounding box (убираем пустые поля)
        2. Масштабируем так, чтобы вписалось в блок 20x20
           (в оригинальном MNIST цифры занимают не весь холст 28x28,
           а именно центральные 20x20)
        3. Центрируем в холсте 28x28 по центру масс,
           а не просто геометрически - так делали авторы MNIST
        """
        arr = np.asarray(self.image, dtype=np.float64)

        # Bounding box непустых пикселей
        rows = np.any(arr > 10, axis=1)
        cols = np.any(arr > 10, axis=0)

        if not rows.any() or not cols.any():
            # Пустой холст - просто отдаём нули
            return np.zeros(INPUT_SIZE, dtype=np.float64)

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        cropped = arr[rmin:rmax + 1, cmin:cmax + 1]

        # Масштабируем так, чтобы наибольшая сторона стала 20px,
        # сохраняя пропорции (как делает MNIST-препроцессинг)
        h, w = cropped.shape
        if h > w:
            new_h = 20
            new_w = max(1, round(w * 20 / h))
        else:
            new_w = 20
            new_h = max(1, round(h * 20 / w))

        cropped_img = Image.fromarray(cropped.astype(np.uint8))
        resized = cropped_img.resize((new_w, new_h), Image.LANCZOS)
        resized_arr = np.asarray(resized, dtype=np.float64)

        # Кладём получившийся блок в центр холста 28x28
        canvas28 = np.zeros((28, 28), dtype=np.float64)
        top = (28 - new_h) // 2
        left = (28 - new_w) // 2
        canvas28[top:top + new_h, left:left + new_w] = resized_arr

        # Дополнительное центрирование по центру масс (как в оригинальном MNIST)
        total = canvas28.sum()
        if total > 0:
            ys, xs = np.indices(canvas28.shape)
            cy = (ys * canvas28).sum() / total
            cx = (xs * canvas28).sum() / total
            shift_y = int(round(14 - cy))
            shift_x = int(round(14 - cx))
            canvas28 = np.roll(canvas28, shift_y, axis=0)
            canvas28 = np.roll(canvas28, shift_x, axis=1)

        canvas28 = canvas28 / 255.0
        return canvas28.flatten(order="C")

    def update_prediction(self):
        if not self.model_loaded:
            return

        x = self.get_input_vector()
        probs = self.model.predict(x)
        predicted = int(np.argmax(probs))

        self.result_label.config(text=f"Похоже на: {predicted}")

        self.probs_text.delete("1.0", "end")
        for i, p in enumerate(probs):
            bar = "█" * int(p * 20)
            self.probs_text.insert("end", f"{i}: {p*100:5.1f}% {bar}\n")


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()