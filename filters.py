
import numpy as np


# Convert RGB image to Grayscale

def rgb_to_gray(img):

    if len(img.shape) == 2:
        return img

    red = img[:, :, 0]
    green = img[:, :, 1]
    blue = img[:, :, 2]

    gray = 0.299 * red + 0.587 * green + 0.114 * blue

    return np.clip(gray, 0, 255).astype(np.uint8)


# Black and White

def thresholding(img, threshold=128):

    gray = rgb_to_gray(img)

    result = np.where(gray >= threshold, 255, 0)

    return result.astype(np.uint8)


# Brightness

def brightness_adjustment(img, bias=0):

    result = img.astype(np.int16) + bias

    return np.clip(result, 0, 255).astype(np.uint8)


# Contrast Stretching

def contrast_stretching(img):

    image = img.astype(np.float32)

    minimum = image.min()
    maximum = image.max()

    if maximum == minimum:
        return img.copy()

    result = (image - minimum) * 255 / (maximum - minimum)

    return np.clip(result, 0, 255).astype(np.uint8)


# Histogram Equalization

def histogram_equalization(img):

    gray = rgb_to_gray(img)

    histogram = np.zeros(256)

    for value in gray.flatten():
        histogram[value] += 1

    cdf = np.cumsum(histogram)

    nonzero = cdf[cdf > 0]

    if len(nonzero) == 0 or nonzero[-1] == nonzero[0]:
        return gray.copy()

    mapping = (cdf - nonzero[0]) * 255 / (cdf[-1] - nonzero[0])

    mapping = np.clip(mapping, 0, 255).astype(np.uint8)

    return mapping[gray]


# Gamma Correction

def gamma_correction(img, gamma=1.0):

    if gamma <= 0:
        raise ValueError("Gamma must be greater than zero")

    image = img.astype(np.float32) / 255

    result = 255 * np.power(image, gamma)

    return np.clip(result, 0, 255).astype(np.uint8)


# Add Noise

def add_noise(img, amount=25):

    noise = np.random.normal(0, amount, img.shape)

    result = img.astype(np.float32) + noise

    return np.clip(result, 0, 255).astype(np.uint8)


# Median Filter

def median_filter(img, size=3):

    image = rgb_to_gray(img)

    height, width = image.shape

    result = image.copy()

    pad = size // 2

    padded = np.pad(image, pad, mode="edge")

    for y in range(height):
        for x in range(width):

            region = padded[y:y + size, x:x + size]

            result[y, x] = np.median(region)

    return result.astype(np.uint8)


# Average Filter

def average_filter(img, size=3):

    image = rgb_to_gray(img)

    height, width = image.shape

    result = image.copy()

    pad = size // 2

    padded = np.pad(image, pad, mode="edge")

    for y in range(height):
        for x in range(width):

            region = padded[y:y + size, x:x + size]

            result[y, x] = np.mean(region)

    return result.astype(np.uint8)


# Gaussian Kernel

def gaussian_kernel(size=5, sigma=1.0):

    center = size // 2

    kernel = np.zeros((size, size), dtype=np.float32)

    for y in range(size):
        for x in range(size):

            distance = (x - center) ** 2 + (y - center) ** 2

            kernel[y, x] = np.exp(-distance / (2 * sigma ** 2))

    kernel = kernel / kernel.sum()

    return kernel


# Gaussian Blur

def gaussian_filter(img, size=5):

    image = rgb_to_gray(img)

    kernel = gaussian_kernel(size)

    height, width = image.shape

    pad = size // 2

    padded = np.pad(image, pad, mode="edge")

    result = np.zeros((height, width), dtype=np.float32)

    for y in range(height):
        for x in range(width):

            region = padded[y:y + size, x:x + size]

            result[y, x] = np.sum(region * kernel)

    return np.clip(result, 0, 255).astype(np.uint8)


# Butterworth Low Pass

def butterworth_low_pass(img, cutoff=30, order=2):

    image = rgb_to_gray(img).astype(np.float32)

    height, width = image.shape

    y, x = np.indices((height, width))

    distance = np.sqrt(
        (y - height // 2) ** 2 +
        (x - width // 2) ** 2
    )

    mask = 1 / (1 + (distance / cutoff) ** (2 * order))

    transformed = np.fft.fftshift(np.fft.fft2(image))

    result = np.real(
        np.fft.ifft2(np.fft.ifftshift(transformed * mask))
    )

    return np.clip(result, 0, 255).astype(np.uint8)


# Sobel Edge Detection

def sobel_filter(img):

    image = rgb_to_gray(img).astype(np.float32)

    padded = np.pad(image, 1, mode="edge")

    height, width = image.shape

    result = np.zeros((height, width), dtype=np.float32)

    gx = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ])

    gy = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ])

    for y in range(height):
        for x in range(width):

            region = padded[y:y + 3, x:x + 3]

            horizontal = np.sum(region * gx)
            vertical = np.sum(region * gy)

            result[y, x] = np.sqrt(
                horizontal ** 2 + vertical ** 2
            )

    return np.clip(result, 0, 255).astype(np.uint8)


# Laplacian Edge Detection

def laplacian_filter(img):

    image = rgb_to_gray(img).astype(np.float32)

    kernel = np.array([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0]
    ])

    padded = np.pad(image, 1, mode="edge")

    height, width = image.shape

    result = np.zeros((height, width), dtype=np.float32)

    for y in range(height):
        for x in range(width):

            region = padded[y:y + 3, x:x + 3]

            result[y, x] = abs(np.sum(region * kernel))

    return np.clip(result, 0, 255).astype(np.uint8)


# Ideal Low Pass

def ideal_low_pass(img, cutoff=30):

    image = rgb_to_gray(img).astype(np.float32)

    height, width = image.shape

    y, x = np.indices((height, width))

    distance = np.sqrt(
        (y - height // 2) ** 2 +
        (x - width // 2) ** 2
    )

    mask = (distance <= cutoff).astype(np.float32)

    transformed = np.fft.fftshift(np.fft.fft2(image))

    result = np.real(
        np.fft.ifft2(np.fft.ifftshift(transformed * mask))
    )

    return np.clip(result, 0, 255).astype(np.uint8)


# Gaussian Low Pass

def gaussian_low_pass(img, cutoff=30):

    image = rgb_to_gray(img).astype(np.float32)

    height, width = image.shape

    y, x = np.indices((height, width))

    distance = np.sqrt(
        (y - height // 2) ** 2 +
        (x - width // 2) ** 2
    )

    mask = np.exp(-(distance ** 2) / (2 * cutoff ** 2))

    transformed = np.fft.fftshift(np.fft.fft2(image))

    result = np.real(
        np.fft.ifft2(np.fft.ifftshift(transformed * mask))
    )

    return np.clip(result, 0, 255).astype(np.uint8)


# Ideal High Pass

def ideal_high_pass(img, cutoff=30):

    image = rgb_to_gray(img).astype(np.float32)

    height, width = image.shape

    y, x = np.indices((height, width))

    distance = np.sqrt(
        (y - height // 2) ** 2 +
        (x - width // 2) ** 2
    )

    mask = (distance > cutoff).astype(np.float32)

    transformed = np.fft.fftshift(np.fft.fft2(image))

    result = np.real(
        np.fft.ifft2(np.fft.ifftshift(transformed * mask))
    )

    return np.clip(result + 128, 0, 255).astype(np.uint8)


# Gaussian High Pass

def gaussian_high_pass(img, cutoff=30):

    low = gaussian_low_pass(img, cutoff)

    image = rgb_to_gray(img).astype(np.float32)

    result = image - low.astype(np.float32) + 128

    return np.clip(result, 0, 255).astype(np.uint8)


# Butterworth High Pass

def butterworth_high_pass(img, cutoff=30, order=2):

    image = rgb_to_gray(img).astype(np.float32)

    height, width = image.shape

    y, x = np.indices((height, width))

    distance = np.sqrt(
        (y - height // 2) ** 2 +
        (x - width // 2) ** 2
    )

    mask = 1 / (1 + (cutoff / (distance + 0.0001)) ** (2 * order))

    transformed = np.fft.fftshift(np.fft.fft2(image))

    result = np.real(
        np.fft.ifft2(np.fft.ifftshift(transformed * mask))
    )

    return np.clip(result + 128, 0, 255).astype(np.uint8)


# Butterworth High Pass Sharpening

def butterworth_sharpen(img, cutoff=30):

    image = rgb_to_gray(img).astype(np.float32)

    high = butterworth_high_pass(img, cutoff).astype(np.float32)

    result = image + (high - 128)

    return np.clip(result, 0, 255).astype(np.uint8)


# Edge Based Segmentation

def edge_segmentation(img, threshold=100):

    edges = sobel_filter(img)

    return np.where(edges >= threshold, 255, 0).astype(np.uint8)


# Hole Filling using Flood Fill

def hole_filling(img):

    binary = np.where(rgb_to_gray(img) > 128, 255, 0).astype(np.uint8)

    height, width = binary.shape

    visited = np.zeros((height, width), dtype=bool)

    stack = []

    for x in range(width):
        if binary[0, x] == 0:
            stack.append((0, x))
        if binary[height - 1, x] == 0:
            stack.append((height - 1, x))

    for y in range(height):
        if binary[y, 0] == 0:
            stack.append((y, 0))
        if binary[y, width - 1] == 0:
            stack.append((y, width - 1))

    while stack:

        y, x = stack.pop()

        if y < 0 or y >= height or x < 0 or x >= width:
            continue

        if visited[y, x] or binary[y, x] != 0:
            continue

        visited[y, x] = True

        stack.append((y - 1, x))
        stack.append((y + 1, x))
        stack.append((y, x - 1))
        stack.append((y, x + 1))

    result = binary.copy()

    result[(binary == 0) & (~visited)] = 255

    return result


# KNN Color Segmentation

def knn_color_segmentation(img, k=5):

    image = img.astype(np.float32)

    if len(image.shape) == 2:
        image = np.stack([image] * 3, axis=-1)

    height, width, channels = image.shape

    # Use corner pixels as background samples
    # and center pixels as object samples

    samples = []

    labels = []

    points = [
        (0, 0, 0),
        (0, width - 1, 0),
        (height - 1, 0, 0),
        (height - 1, width - 1, 0),
        (height // 2, width // 2, 1)
    ]

    for y, x, label in points:

        samples.append(image[y, x, :3])

        labels.append(label)

    samples = np.array(samples)

    labels = np.array(labels)

    result = np.zeros((height, width), dtype=np.uint8)

    for y in range(height):
        for x in range(width):

            pixel = image[y, x, :3]

            distances = np.sqrt(
                np.sum((samples - pixel) ** 2, axis=1)
            )

            nearest = np.argsort(distances)[:k]

            votes = labels[nearest]

            result[y, x] = 255 if np.sum(votes) > len(votes) / 2 else 0

    return result
