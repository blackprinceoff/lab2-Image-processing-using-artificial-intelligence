# «Проста підготовка зображення до розпізнавання»

import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import mnist
from skimage.restoration import denoise_tv_chambolle

# ──────────────────────────────────────────────────────────────
# Завантаження моделі
# ──────────────────────────────────────────────────────────────
if not os.path.exists("mnist_model.keras"):
    print("Файл 'mnist_model.keras' не знайдено!")
    print("Спершу запустіть train.py з ЛР №1.")
    exit()

print("Завантаження моделі...")
model = load_model("mnist_model.keras")
print("Модель завантажена успішно.\n")

os.makedirs("photos", exist_ok=True)


# ══════════════════════════════════════════════════════════════
#  ДОПОМІЖНІ ФУНКЦІЇ ДЛЯ UNICODE ШЛЯХІВ
# ══════════════════════════════════════════════════════════════

def imread_unicode(path):
    """cv2.imread з підтримкою кирилиці/пробілів у шляху."""
    try:
        img = cv2.imread(path)
        if img is not None:
            return img
    except Exception:
        pass
    try:
        with open(path, 'rb') as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path, img):
    """cv2.imwrite з підтримкою кирилиці/пробілів у шляху."""
    try:
        result = cv2.imwrite(path, img)
        if result:
            return True
    except Exception:
        pass
    try:
        ext = os.path.splitext(path)[1]
        success, encoded = cv2.imencode(ext, img)
        if success:
            with open(path, 'wb') as f:
                f.write(encoded.tobytes())
            return True
    except Exception:
        return False


# ══════════════════════════════════════════════════════════════
#  1. НОРМАЛІЗАЦІЯ МАСШТАБУ ДО СТАНДАРТУ MNIST (28×28)
# ══════════════════════════════════════════════════════════════

def extract_dominant_color(img_bgr):
    """Детекція кольору ручки (фіолетова, синя, чорна, червона)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    masks = []

    mask_purple = cv2.inRange(hsv, (100, 30, 30), (160, 255, 255))
    masks.append(mask_purple)
    mask_blue = cv2.inRange(hsv, (90, 40, 20), (135, 255, 200))
    masks.append(mask_blue)
    mask_dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, 80))
    masks.append(mask_dark)
    mask_red1 = cv2.inRange(hsv, (0, 50, 50), (10, 255, 255))
    mask_red2 = cv2.inRange(hsv, (170, 50, 50), (180, 255, 255))
    masks.append(cv2.add(mask_red1, mask_red2))

    combined = masks[0]
    for m in masks[1:]:
        combined = cv2.bitwise_or(combined, m)
    return combined


def remove_grid_lines_from_binary(binary):
    """Видаляє лінії клітинок зошита — більш акуратно."""
    h, w = binary.shape

    # Горизонтальні лінії — тільки довгі (>60% ширини)
    h_len = max(int(w * 0.6), 40)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel, iterations=1)

    # Вертикальні лінії — тільки довгі (>60% висоти)
    v_len = max(int(h * 0.6), 40)
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel, iterations=1)

    lines = cv2.add(h_lines, v_lines)
    # Менше розширення — щоб не чіпати цифру
    lines = cv2.dilate(lines, np.ones((2, 2), np.uint8), iterations=1)
    cleaned = cv2.subtract(binary, lines)

    # Відновлення розривів у цифрі після видалення ліній
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_k, iterations=2)
    return cleaned


def normalize_to_mnist(image_path, use_color_detection=True, remove_grid=True):
    img = imread_unicode(image_path)
    if img is None:
        print(f"  ✗ Неможливо прочитати: {image_path}")
        return None, None, {}
    original = img.copy()
    debug = {}

    # Зменшуємо якщо надто великий
    h, w = img.shape[:2]
    max_side = 1200
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        img = cv2.resize(img, None, fx=scale, fy=scale)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    debug["gray"] = gray.copy()

    mean_val = np.mean(gray)
    is_dark_background = mean_val < 100

    if is_dark_background:
        debug["method"] = "mnist-style"
        _, binary = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    elif use_color_detection and len(img.shape) == 3:
        color_mask = extract_dominant_color(img)
        non_zero = cv2.countNonZero(color_mask)
        total = color_mask.shape[0] * color_mask.shape[1]

        if 0.005 * total < non_zero < 0.35 * total:
            dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            color_mask = cv2.dilate(color_mask, dilate_k, iterations=2)
            binary = color_mask
            debug["method"] = "color"
        else:
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 21, 8)
            debug["method"] = "adaptive"
    else:
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 21, 8)
        debug["method"] = "adaptive"

    debug["binary_raw"] = binary.copy()

    if remove_grid and not is_dark_background:
        binary = remove_grid_lines_from_binary(binary)
    debug["binary_clean"] = binary.copy()

    # Морфологічне закриття
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=3)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print(f"  ✗ Цифру не знайдено: {image_path}")
        return None, original, debug

    img_area = binary.shape[0] * binary.shape[1]
    min_area = img_area * 0.002
    valid = [c for c in contours if cv2.contourArea(c) > min_area]

    if not valid:
        valid = sorted(contours, key=cv2.contourArea, reverse=True)[:1]

    valid = sorted(valid, key=cv2.contourArea, reverse=True)[:3]
    all_points = np.vstack(valid)
    x, y, w, h = cv2.boundingRect(all_points)
    digit = binary[y:y + h, x:x + w]
    debug["digit_crop"] = digit.copy()

    max_dim = max(w, h)
    pad = int(max_dim * 0.4)
    sq = max_dim + 2 * pad
    square = np.zeros((sq, sq), dtype=np.uint8)
    xo = (sq - w) // 2
    yo = (sq - h) // 2
    square[yo:yo + h, xo:xo + w] = digit

    resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)

    if resized.max() > 0:
        resized = (resized / resized.max() * 255).astype(np.uint8)

    M = cv2.moments(resized)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        shift = np.float32([[1, 0, 14 - cx], [0, 1, 14 - cy]])
        resized = cv2.warpAffine(resized, shift, (28, 28))

    debug["final_28x28"] = resized.copy()
    return resized.astype("float32") / 255.0, original, debug


# ══════════════════════════════════════════════════════════════
#  2. ROF ДЕНОІЗИНГ
# ══════════════════════════════════════════════════════════════

def rof_denoise(image, weight=0.12):
    """ROF (Rudin-Osher-Fatemi) Total Variation деноізинг."""
    denoised = denoise_tv_chambolle(image, weight=weight)
    return denoised.astype("float32")


# ══════════════════════════════════════════════════════════════
#  3. СЕРІЯ РОЗПІЗНАВАНЬ З ОБЕРТАННЯМ
# ══════════════════════════════════════════════════════════════

def rotate_image(image, angle):
    """Обертає 28×28 зображення навколо центру."""
    M = cv2.getRotationMatrix2D((14, 14), angle, 1.0)
    return cv2.warpAffine(image, M, (28, 28),
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def rotate_and_recognize(image,
                         angle_min=-30, angle_max=30, angle_step=5):
    """Серія обертань → softmax → агрегація трьома методами."""
    angles = list(range(angle_min, angle_max + 1, angle_step))
    records = []

    for a in angles:
        rotated = rotate_image(image, a)
        probs = model.predict(rotated.reshape(1, 28, 28, 1), verbose=0)[0]
        records.append({
            "angle": a,
            "image": rotated,
            "probs": probs,
            "digit": int(np.argmax(probs)),
            "conf": float(np.max(probs)),
        })

    all_probs = np.array([r["probs"] for r in records])

    avg = np.mean(all_probs, axis=0)
    avg_digit = int(np.argmax(avg))

    w = np.max(all_probs, axis=1)
    wavg = np.average(all_probs, axis=0, weights=w)
    wavg_digit = int(np.argmax(wavg))

    votes = np.bincount([r["digit"] for r in records], minlength=10)
    vote_digit = int(np.argmax(votes))

    best_idx = int(np.argmax([r["conf"] for r in records]))
    best = records[best_idx]

    return {
        "records": records,
        "angles": angles,
        "avg_probs": avg,
        "avg_digit": avg_digit,
        "avg_conf": float(avg[avg_digit]) * 100,
        "wavg_digit": wavg_digit,
        "wavg_conf": float(wavg[wavg_digit]) * 100,
        "vote_digit": vote_digit,
        "vote_counts": votes,
        "best_angle": best["angle"],
        "best_digit": best["digit"],
        "best_conf": best["conf"] * 100,
    }


# ══════════════════════════════════════════════════════════════
#  ПОВНИЙ ПАЙПЛАЙН
# ══════════════════════════════════════════════════════════════

def process_photo(image_path, true_label=None, custom_angle_range=None):
    """Повний ланцюжок: нормалізація → ROF → обертання → агрегація."""
    print(f"\n{'─' * 60}")
    print(f"  Файл: {image_path}")
    print(f"{'─' * 60}")

    normalized, original, debug = normalize_to_mnist(image_path)
    if normalized is None:
        return None

    print(f"  Метод бінаризації: {debug.get('method', '?')}")

    denoised = rof_denoise(normalized, weight=0.12)

    if custom_angle_range:
        a_min, a_max, a_step = custom_angle_range
    else:
        a_min, a_max, a_step = -30, 30, 5

    res = rotate_and_recognize(denoised, a_min, a_max, a_step)

    print(f"  Діапазон обертання: [{a_min}, {a_max}], крок {a_step}")
    print(f"  Кількість кутів: {len(res['records'])}")
    print()
    print(f"  Метод середніх ймовірностей : {res['avg_digit']}  "
          f"({res['avg_conf']:.1f} %)")
    print(f"  Метод зваженого середнього  : {res['wavg_digit']}  "
          f"({res['wavg_conf']:.1f} %)")
    print(f"  Метод голосування           : {res['vote_digit']}  "
          f"(голосів {res['vote_counts'][res['vote_digit']]}/"
          f"{len(res['records'])})")
    print(f"  Найкращий кут {res['best_angle']:+d}"
          f"            : {res['best_digit']}  "
          f"({res['best_conf']:.1f} %)")

    if true_label is not None:
        ok = "VIRNO" if res["avg_digit"] == true_label else "NEVIRNO"
        print(f"  Очікувана цифра             : {true_label}  -> {ok}")

    print(f"\n  Матриця ймовірностей (avg softmax вихід):")
    for i, p in enumerate(res['avg_probs']):
        print(f"  Клас [{i}]: {p * 100:8.4f}%")
    print(f"  Вектор: {res['avg_probs']}")

    # ── НОВА ТАБЛИЦЯ: впевненість по класах для кожного кута ──
    print(f"\n  Впевненість по класах (0–9) для кожного кута:")
    header = f"  {'Angle':>6} | " + " | ".join(f"{d:>6}" for d in range(10))
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in res["records"]:
        best_d = int(np.argmax(r["probs"]))
        row_parts = []
        for d in range(10):
            val = f"{r['probs'][d] * 100:5.1f}%"
            # Позначаємо зірочкою найвищий клас
            row_parts.append(f"{val}*" if d == best_d else f"{val} ")
        row = f"  {r['angle']:>+6} | " + " | ".join(row_parts)
        print(row)

    _visualize(original, normalized, denoised, res, debug,
               image_path, true_label)
    return res


def _visualize(original, normalized, denoised, res, debug,
               image_path, true_label):
    """Візуалізація всіх етапів обробки."""
    fig = plt.figure(figsize=(22, 12))
    fig.suptitle(f"Obrobka: {os.path.basename(image_path)}", fontsize=14,
                 fontweight="bold")

    # Рядок 1: етапи обробки
    ax = fig.add_subplot(4, 6, 1)
    show = cv2.cvtColor(original, cv2.COLOR_BGR2RGB) \
        if original.ndim == 3 else original
    ax.imshow(show); ax.set_title("Original", fontsize=9); ax.axis("off")

    if "gray" in debug:
        ax = fig.add_subplot(4, 6, 2)
        ax.imshow(debug["gray"], cmap="gray")
        ax.set_title("Grayscale", fontsize=9); ax.axis("off")

    if "binary_raw" in debug:
        ax = fig.add_subplot(4, 6, 3)
        ax.imshow(debug["binary_raw"], cmap="gray")
        ax.set_title(f"Binary ({debug.get('method', '')})", fontsize=9)
        ax.axis("off")

    if "binary_clean" in debug:
        ax = fig.add_subplot(4, 6, 4)
        ax.imshow(debug["binary_clean"], cmap="gray")
        ax.set_title("Grid removed", fontsize=9); ax.axis("off")

    ax = fig.add_subplot(4, 6, 5)
    ax.imshow(normalized, cmap="gray")
    ax.set_title("28x28 normalized", fontsize=9); ax.axis("off")

    ax = fig.add_subplot(4, 6, 6)
    ax.imshow(denoised, cmap="gray")
    ax.set_title("After ROF", fontsize=9); ax.axis("off")

    # Рядок 2: обернені зображення
    recs = res["records"]
    n_show = min(12, len(recs))
    step = max(1, len(recs) // n_show)
    for i in range(n_show):
        idx = min(i * step, len(recs) - 1)
        r = recs[idx]
        ax = fig.add_subplot(4, 12, 12 + i + 1)
        ax.imshow(r["image"], cmap="gray")
        clr = "green" if r["digit"] == res["avg_digit"] else "orange"
        ax.set_title(f"{r['angle']:+d}->{r['digit']}", fontsize=7, color=clr)
        ax.axis("off")

    # Рядок 3: графіки
    ax = fig.add_subplot(4, 2, 5)
    colors = ["#2ecc71" if i == res["avg_digit"] else "#bdc3c7"
              for i in range(10)]
    ax.barh(range(10), res["avg_probs"] * 100, color=colors)
    ax.set_yticks(range(10))
    ax.set_xlabel("Confidence (%)")
    ttl = f"Result: {res['avg_digit']}  ({res['avg_conf']:.1f} %)"
    if true_label is not None:
        sym = "OK" if res["avg_digit"] == true_label else "WRONG"
        ttl += f"   [expected: {true_label} {sym}]"
    ax.set_title(ttl)

    ax = fig.add_subplot(4, 2, 6)
    angles = [r["angle"] for r in recs]
    for d in range(10):
        vals = [r["probs"][d] * 100 for r in recs]
        if max(vals) > 5:
            ax.plot(angles, vals, "-o", label=str(d), markersize=3)
    ax.set_xlabel("Rotation angle")
    ax.set_ylabel("Confidence (%)")
    ax.set_title("Confidence vs rotation angle")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(True, alpha=0.3)

    # ── Рядок 4: НОВА ТАБЛИЦЯ — впевненість для кожного класу 0–9 ──
    ax = fig.add_subplot(4, 1, 4)
    ax.axis("off")

    col_labels = ["Angle"] + [str(d) for d in range(10)]

    table_data = []
    for r in recs:
        row = [f"{r['angle']:+d}"]
        for d in range(10):
            row.append(f"{r['probs'][d] * 100:.1f}%")
        table_data.append(row)

    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1, 1.2)

    # Підсвітити найвищу впевненість у кожному рядку зеленим
    for row_idx, r in enumerate(recs):
        best_digit = int(np.argmax(r["probs"]))
        # +1 зсув по рядку (заголовок), +1 зсув по колонці (колонка Angle)
        cell = table[row_idx + 1, best_digit + 1]
        cell.set_facecolor("#2ecc71")
        cell.set_text_props(color="white", fontweight="bold")

    ax.set_title("Confidence per angle for each class (0–9)", fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = f"result_{os.path.splitext(os.path.basename(image_path))[0]}.png"
    plt.savefig(out, dpi=150)
    plt.show()
    print(f"  Saved: {out}")


# ══════════════════════════════════════════════════════════════
#  ОБРОБКА ПАПКИ
# ══════════════════════════════════════════════════════════════

def process_folder(folder="photos", custom_angle_range=None):
    """Обробляє всі зображення з папки."""
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, e)))
        files.extend(glob.glob(os.path.join(folder, "**", e), recursive=True))
    files = sorted(set(files))

    if not files:
        print(f"No images found in '{folder}'.")
        return

    print(f"Found {len(files)} images")
    summary = []

    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        true_label = None
        for ch in name:
            if ch.isdigit():
                true_label = int(ch)
                break
        res = process_photo(path, true_label, custom_angle_range)
        if res:
            summary.append((path, true_label, res))

    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print(f"{'=' * 60}")
    correct, total_labeled = 0, 0
    for path, true, res in summary:
        pred = res["avg_digit"]
        conf = res["avg_conf"]
        mark = ""
        if true is not None:
            total_labeled += 1
            if pred == true:
                correct += 1
                mark = " OK"
            else:
                mark = " WRONG"
        print(f"  {os.path.basename(path):35s} -> {pred}  "
              f"({conf:5.1f} %){mark}")
    if total_labeled:
        print(f"\n  Accuracy: {correct}/{total_labeled} "
              f"= {correct / total_labeled * 100:.1f} %")


# ══════════════════════════════════════════════════════════════
#  ПОВОРОТ ФОТО ТА ЗБЕРЕЖЕННЯ
# ══════════════════════════════════════════════════════════════

def rotate_and_save_photo(image_path, angles_list):
    """Повертає фото на вказані кути та зберігає."""
    img = imread_unicode(image_path)
    if img is None:
        print(f"  Cannot read: {image_path}")
        return []

    h, w = img.shape[:2]
    center = (w // 2, h // 2)

    directory = os.path.dirname(image_path)
    name_no_ext = os.path.splitext(os.path.basename(image_path))[0]
    ext = os.path.splitext(image_path)[1]

    saved_files = []

    for angle in angles_list:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        cos_a = abs(M[0, 0])
        sin_a = abs(M[0, 1])
        new_w = int(h * sin_a + w * cos_a)
        new_h = int(h * cos_a + w * sin_a)
        M[0, 2] += (new_w - w) / 2
        M[1, 2] += (new_h - h) / 2

        rotated = cv2.warpAffine(img, M, (new_w, new_h),
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(255, 255, 255))

        angle_str = str(angle) if angle >= 0 else f"m{abs(angle)}"
        out_name = f"{name_no_ext}_{angle_str}{ext}"
        out_path = os.path.join(directory, out_name) if directory else out_name

        imwrite_unicode(out_path, rotated)
        saved_files.append(out_path)
        print(f"  {angle:+4d} -> {out_path}")

    print(f"\n  Saved {len(saved_files)} files.")

    n = len(angles_list) + 1
    cols = min(n, 6)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = np.array(axes).flatten()

    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original (0)", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    for i, (angle, path) in enumerate(zip(angles_list, saved_files)):
        rotated_img = imread_unicode(path)
        if rotated_img is not None:
            axes[i + 1].imshow(cv2.cvtColor(rotated_img, cv2.COLOR_BGR2RGB))
        axes[i + 1].set_title(f"{angle:+d}", fontsize=10)
        axes[i + 1].axis("off")

    for j in range(len(angles_list) + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"Rotations: {os.path.basename(image_path)}", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f"rotations_{name_no_ext}.png", dpi=150)
    plt.show()
    return saved_files


def rotate_and_save_interactive():
    """Інтерактивний режим повороту фото."""
    path = input("  Path to image: ").strip().strip('"\'')
    if not os.path.isfile(path):
        print(f"  File not found: {path}")
        return

    print()
    print("  How to enter angles:")
    print("    One angle:        30")
    print("    Multiple:         15 30 45 90")
    print("    Negative:         -30 -15 15 30")
    print("    Range:            range -45 45 15")
    print()

    angles_input = input("  Rotation angles: ").strip()
    if not angles_input:
        print("  No angles specified.")
        return

    angles = []
    parts = angles_input.split()

    if parts[0].lower() == "range":
        try:
            if len(parts) == 4:
                a_min, a_max, a_step = int(parts[1]), int(parts[2]), int(parts[3])
            elif len(parts) == 3:
                a_min, a_max, a_step = int(parts[1]), int(parts[2]), 15
            else:
                print("  Format: range <min> <max> [step]")
                return
            angles = [a for a in range(a_min, a_max + 1, a_step) if a != 0]
        except ValueError:
            print("  Invalid values.")
            return
    else:
        try:
            angles = [int(x) for x in parts if int(x) != 0]
        except ValueError:
            print("  Invalid values.")
            return

    if not angles:
        print("  No angles to rotate.")
        return

    print(f"\n  Angles: {angles}")
    print(f"  Will create {len(angles)} files.\n")

    saved = rotate_and_save_photo(path, angles)

    if saved:
        ans = input("\n  Process saved files? (y/n): ").strip().lower()
        if ans in ("y", "yes"):
            name = os.path.basename(path)
            true_label = None
            for ch in name:
                if ch.isdigit():
                    true_label = int(ch)
                    break
            for f in saved:
                process_photo(f, true_label)


# ══════════════════════════════════════════════════════════════
#  ГЕНЕРАЦІЯ ТЕСТОВИХ ЗОБРАЖЕНЬ
# ══════════════════════════════════════════════════════════════

def generate_test_images(n=10, out_folder="photos/generated"):
    """Генерує імітацію фото з MNIST."""
    os.makedirs(out_folder, exist_ok=True)
    (_, _), (x_test, y_test) = mnist.load_data()
    noise_levels = (0, 0.15, 0.3, 0.5)

    indices = np.random.choice(len(x_test), n, replace=False)
    for idx in indices:
        digit = int(y_test[idx])
        img = x_test[idx].astype("float32")

        noise_lvl = float(np.random.choice(noise_levels))
        angle = int(np.random.randint(-35, 36))

        if noise_lvl > 0:
            img = np.clip(img + np.random.normal(0, noise_lvl * 255, img.shape),
                          0, 255)
        if angle != 0:
            M = cv2.getRotationMatrix2D((14, 14), angle, 1.0)
            img = cv2.warpAffine(img.astype("uint8"), M, (28, 28),
                                 borderValue=0).astype("float32")

        big = cv2.resize(img.astype("uint8"), (200, 200),
                         interpolation=cv2.INTER_CUBIC)
        fname = f"{digit}_idx{idx}_noise{noise_lvl:.2f}_angle{angle:+d}.png"
        imwrite_unicode(os.path.join(out_folder, fname), big)

    print(f"Generated {n} images in '{out_folder}/'")


# ══════════════════════════════════════════════════════════════
#  ДЕМОНСТРАЦІЇ
# ══════════════════════════════════════════════════════════════

def demo_rof():
    """Демонстрація ROF деноізингу."""
    (_, _), (x_test, y_test) = mnist.load_data()
    idx = np.random.randint(len(x_test))
    orig = x_test[idx].astype("float32") / 255.0
    label = int(y_test[idx])

    noise_sigmas = [0.1, 0.3, 0.5, 0.7]
    weights = [0.05, 0.1, 0.15, 0.25]

    rows, cols = len(noise_sigmas), len(weights) + 2
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    fig.suptitle(f"ROF denoising - digit {label}", fontsize=14)

    for i, sigma in enumerate(noise_sigmas):
        noisy = np.clip(orig + np.random.normal(0, sigma, orig.shape),
                        0, 1).astype("float32")

        axes[i][0].imshow(noisy, cmap="gray")
        axes[i][0].set_title(f"sigma={sigma}", fontsize=9); axes[i][0].axis("off")

        p = model.predict(noisy.reshape(1, 28, 28, 1), verbose=0)[0]
        d, c = int(np.argmax(p)), float(np.max(p)) * 100
        clr = "green" if d == label else "red"
        axes[i][1].imshow(noisy, cmap="gray")
        axes[i][1].set_title(f"no ROF: {d} ({c:.0f}%)", fontsize=9, color=clr)
        axes[i][1].axis("off")

        for j, w in enumerate(weights):
            dn = rof_denoise(noisy, weight=w)
            p = model.predict(dn.reshape(1, 28, 28, 1), verbose=0)[0]
            d, c = int(np.argmax(p)), float(np.max(p)) * 100
            clr = "green" if d == label else "red"
            axes[i][j + 2].imshow(dn, cmap="gray")
            axes[i][j + 2].set_title(f"w={w}: {d} ({c:.0f}%)",
                                     fontsize=9, color=clr)
            axes[i][j + 2].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("demo_rof.png", dpi=150); plt.show()
    print("Saved: demo_rof.png")


def demo_rotation():
    """Демонстрація серії обертань."""
    (_, _), (x_test, y_test) = mnist.load_data()
    idx = np.random.randint(len(x_test))
    orig = x_test[idx].astype("float32") / 255.0
    label = int(y_test[idx])

    applied_angle = int(np.random.randint(-35, 36))
    sigma = 0.25
    noisy = np.clip(orig + np.random.normal(0, sigma, orig.shape),
                    0, 1).astype("float32")
    M = cv2.getRotationMatrix2D((14, 14), applied_angle, 1.0)
    distorted = cv2.warpAffine(noisy, M, (28, 28), borderValue=0)

    denoised = rof_denoise(distorted, weight=0.12)
    res = rotate_and_recognize(denoised, -45, 45, 5)

    print(f"\n  Digit {label}, rotation {applied_angle:+d}, sigma={sigma}")
    print(f"  Average:  {res['avg_digit']}  ({res['avg_conf']:.1f} %)")
    print(f"  Weighted: {res['wavg_digit']}  ({res['wavg_conf']:.1f} %)")
    print(f"  Voting:   {res['vote_digit']}")

    fig = plt.figure(figsize=(18, 8))
    fig.suptitle(f"Digit {label}, rotation {applied_angle:+d}, sigma={sigma}",
                 fontsize=14)

    for i, (im, ttl) in enumerate([(orig, "Original"),
                                    (distorted, f"Noisy+{applied_angle:+d}"),
                                    (denoised, "After ROF")]):
        ax = fig.add_subplot(2, 5, i + 1)
        ax.imshow(im, cmap="gray"); ax.set_title(ttl); ax.axis("off")

    recs = res["records"]
    show_n = min(7, len(recs))
    step = max(1, len(recs) // show_n)
    for i in range(show_n):
        r = recs[min(i * step, len(recs) - 1)]
        ax = fig.add_subplot(2, 7, 7 + i + 1)
        ax.imshow(r["image"], cmap="gray")
        clr = "green" if r["digit"] == label else "red"
        ax.set_title(f"{r['angle']:+d}->{r['digit']} ({r['conf']*100:.0f}%)",
                     fontsize=8, color=clr)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("demo_rotation.png", dpi=150); plt.show()


# ══════════════════════════════════════════════════════════════
#  ГОЛОВНЕ МЕНЮ
# ══════════════════════════════════════════════════════════════

def main_menu():
    custom_angles = None

    while True:
        angle_info = (f"{custom_angles[0]} .. {custom_angles[1]}, "
                      f"step {custom_angles[2]}" if custom_angles
                      else "-30 .. +30, step 5 (default)")

        print(f"\n{'=' * 25}  LAB 2  {'=' * 25}")
        print("  Image preprocessing for recognition")
        print(f"  Rotation range: {angle_info}")
        print(f"{'─' * 60}")
        print("  1. Process one photo")
        print("  2. Process folder")
        print("  3. Generate test images")
        print("  4. ROF denoising demo")
        print("  5. Rotation demo")
        print("  6. Set rotation range")
        print("  7. Rotate photo and save copies")
        print("  8. Model architecture")
        print("  0. Exit")
        print(f"{'─' * 60}")

        ch = input("  Your choice: ").strip()

        if ch == "1":
            path = input("  Path to image: ").strip().strip('"\'')
            if not os.path.isfile(path):
                print(f"  File not found: {path}")
                continue
            lbl = input("  Correct digit (Enter to skip): ").strip()
            true_label = int(lbl) if lbl.isdigit() else None
            process_photo(path, true_label, custom_angles)

        elif ch == "2":
            folder = input("  Folder (Enter = 'photos'): ").strip() or "photos"
            if os.path.isdir(folder):
                process_folder(folder, custom_angles)
            else:
                print(f"  Folder not found: {folder}")

        elif ch == "3":
            ns = input("  Count (Enter = 10): ").strip()
            generate_test_images(int(ns) if ns.isdigit() else 10)

        elif ch == "4":
            demo_rof()

        elif ch == "5":
            demo_rotation()

        elif ch == "6":
            print(f"\n  Current range: {angle_info}")
            try:
                a_min = int(input("  Min angle (e.g. -45): "))
                a_max = int(input("  Max angle (e.g. 45): "))
                a_step = int(input("  Step (e.g. 5): "))
                if a_step <= 0: a_step = 5
                custom_angles = (a_min, a_max, a_step)
                print(f"  Set: {a_min} .. {a_max}, step {a_step}")
            except ValueError:
                print("  Invalid value.")

        elif ch == "7":
            rotate_and_save_interactive()

        elif ch == "8":
            model.summary()

        elif ch == "0":
            print("Exit.")
            break


if __name__ == "__main__":
    main_menu()