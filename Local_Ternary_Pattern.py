import numpy as np


def get_pixel_of_ltp(gray_image, center, x, y):
    t = 0.02
    new_value = 0
    try:
        if gray_image[x][y] >= center + t:
            new_value = 1
        elif gray_image[x][y] <= center - t:
            new_value = -1
    except:
        pass

    return new_value


# Function for calculating ltp

def calculated_pixel_of_ltp(gray_image, x, y):
    val_ar = []
    center = gray_image[x][y]

    # top_left
    val_ar.append(get_pixel_of_ltp(gray_image, center, x - 1, y - 1))

    # top
    val_ar.append(get_pixel_of_ltp(gray_image, center, x - 1, y))

    # top_right
    val_ar.append(get_pixel_of_ltp(gray_image, center, x - 1, y + 1))

    # right
    val_ar.append(get_pixel_of_ltp(gray_image, center, x, y + 1))

    # bottom_right
    val_ar.append(get_pixel_of_ltp(gray_image, center, x + 1, y + 1))

    # bottom
    val_ar.append(get_pixel_of_ltp(gray_image, center, x + 1, y))

    # bottom_left
    val_ar.append(get_pixel_of_ltp(gray_image, center, x + 1, y - 1))

    # left
    val_ar.append(get_pixel_of_ltp(gray_image, center, x, y - 1))
    power_val = [1, 2, 4, 8, 16, 32, 64, 128]
    val = 0
    for i in range(len(val_ar)):
        val += val_ar[i] * power_val[i]

    return val


def calculate_ltp(gray_image):
    height, width = gray_image.shape
    img_ltp = np.zeros((height, width), np.uint8)
    for i in range(0, height):
        for j in range(0, width):
            img_ltp[i, j] = calculated_pixel_of_ltp(gray_image, i, j)
    return img_ltp
