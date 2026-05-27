import wave
import time
import numpy as np
import matplotlib.pyplot as plt


def read_wav_file(filename):
    try:
        wav_file = wave.open(filename, 'rb')
    except FileNotFoundError:
        print("Ошибка: WAV-файл не найден.")
        return None, None, None

    channels = wav_file.getnchannels()
    sample_width = wav_file.getsampwidth()
    sample_rate = wav_file.getframerate()
    frames_count = wav_file.getnframes()

    print("\nПараметры WAV-файла:")
    print(f"Количество каналов: {channels}")
    print(f"Разрядность: {sample_width * 8} бит")
    print(f"Частота дискретизации: {sample_rate} Гц")
    print(f"Количество отсчетов: {frames_count}")

    if sample_width != 2:
        print("Ошибка: поддерживаются только 16-bit WAV.")
        return None, None, None

    frames = wav_file.readframes(frames_count)
    wav_file.close()

    signal = np.frombuffer(frames, dtype=np.int16)

    if channels == 2:
        signal = signal[::2]

    return signal, sample_rate, frames_count


def show_pie_chart(signal, count):
    signal_part = signal[:count]

    parts_count = 10 if count >= 10 else count
    chunks = np.array_split(signal_part, parts_count)

    db_values = []

    for chunk in chunks:
        if len(chunk) == 0:
            db_values.append(0)
            continue

        rms = np.sqrt(np.mean(chunk.astype(np.float64) ** 2))

        db = 0 if rms <= 0 else 20 * np.log10(rms)
        db_values.append(abs(db))

    labels = [f"Часть {i+1}" for i in range(len(db_values))]

    plt.figure(figsize=(8, 8))
    plt.pie(db_values, labels=labels, autopct='%1.1f%%')
    plt.title("Уровень громкости (дБ)")


def show_oscillogram(signal, sample_rate):
    time_axis = np.arange(len(signal)) / sample_rate

    plt.figure(figsize=(12, 5))
    plt.plot(time_axis, signal)

    plt.title("Осциллограмма")
    plt.xlabel("Время, сек")
    plt.ylabel("Амплитуда")
    plt.grid()


def show_spectrum(signal, sample_rate):
    dft = np.fft.fft(signal)

    spectrum = np.log(dft.real ** 2 + dft.imag ** 2 + 1)
    freq = np.fft.fftfreq(len(signal), d=1 / sample_rate)

    half = len(signal) // 2

    plt.figure(figsize=(12, 5))
    plt.plot(freq[:half], spectrum[:half])

    plt.title("Спектр (ln(Re² + Im²))")
    plt.xlabel("Гц")
    plt.ylabel("Амплитуда")
    plt.grid()


def show_histogram(signal):
    plt.figure(figsize=(10, 5))
    plt.hist(signal, bins=50)

    plt.title("Гистограмма")
    plt.xlabel("Амплитуда")
    plt.ylabel("Количество")
    plt.grid()


def main():
    start_time = time.time()

    filename = input("Введите WAV файл: ")

    signal, sample_rate, frames_count = read_wav_file(filename)

    if signal is None:
        input("Enter для выхода...")
        return

    try:
        count = int(input("Введите количество отсчетов: "))
    except ValueError:
        print("Ошибка ввода")
        input("Enter для выхода...")
        return

    if count <= 0:
        print("Ошибка: число должно быть > 0")
        input("Enter для выхода...")
        return

    if count > len(signal):
        count = len(signal)

    print("Построение графиков...")

    show_pie_chart(signal, count)
    show_oscillogram(signal, sample_rate)
    show_spectrum(signal, sample_rate)
    show_histogram(signal)

    plt.show()

    end_time = time.time()

    print(f"Время выполнения: {end_time - start_time:.6f} sec")

    input("Нажмите Enter для выхода...")


if __name__ == "__main__":
    main()