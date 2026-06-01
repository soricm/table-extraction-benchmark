"""
XY cut document layout? Visualization cut and generate new images with of without padding.
"""

import numpy as np


# Code from https://github.com/Sanster/xy-cut
# from: https://dothinking.github.io/2021-06-19-%E9%80%92%E5%BD%92%E6%8A%95%E5%BD%B1%E5%88%86%E5%89%B2%E7%AE%97%E6%B3%95/#:~:text=%E9%80%92%E5%BD%92%E6%8A%95%E5%BD%B1%E5%88%86%E5%89%B2%EF%BC%88Recursive%20XY,%EF%BC%8C%E5%8F%AF%E4%BB%A5%E5%88%92%E5%88%86%E6%AE%B5%E8%90%BD%E3%80%81%E8%A1%8C%E3%80%82
def split_projection_profile(arr_values: np.array, min_value: float, min_gap: float):
    """Split projection profile:

    ```
                              ┌──┐
         arr_values           │  │       ┌─┐───
             ┌──┐             │  │       │ │ |
             │  │             │  │ ┌───┐ │ │min_value
             │  │<- min_gap ->│  │ │   │ │ │ |
         ────┴──┴─────────────┴──┴─┴───┴─┴─┴─┴───
         0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16
    ```

    Args:
        arr_values (np.array): 1-d array representing the projection profile.
        min_value (float): Ignore the profile if `arr_value` is less than `min_value`.
        min_gap (float): Ignore the gap if less than this value.

    Returns:
        tuple: Start indexes and end indexes of split groups.
    """
    # all indexes with projection height exceeding the threshold
    arr_index = np.where(arr_values > min_value)[0]
    if not len(arr_index):
        return

    # find zero intervals between adjacent projections
    # |  |                    ||
    # ||||<- zero-interval -> |||||
    arr_diff = arr_index[1:] - arr_index[0:-1]
    arr_diff_index = np.where(arr_diff > min_gap)[0]
    arr_zero_intvl_start = arr_index[arr_diff_index]
    arr_zero_intvl_end = arr_index[arr_diff_index + 1]

    # convert to index of projection range:
    # the start index of zero interval is the end index of projection
    arr_start = np.insert(arr_zero_intvl_end, 0, arr_index[0])
    arr_end = np.append(arr_zero_intvl_start, arr_index[-1])
    arr_end += 1  # end index will be excluded as index slice

    return arr_start, arr_end


# End of function from xy-cut


def projection_by_pixel(image: np.array, axis):
    assert axis in [0, 1]
    image = 255 - image
    profil = image.sum(axis) / 255
    # print(profil.max())
    return profil  # /profil.max() * 500


def intersection_cut(split_x, split_y):
    bbox = []
    if split_x and split_y:
        for startx, endx in zip(split_x[0], split_x[1]):
            for starty, endy in zip(split_y[0], split_y[1]):
                # x-, y-, x+, y+
                bbox.append([startx, starty, endx, endy])
    return bbox


def recur(image, min_gap=50, startx=0, endx=None, starty=0, endy=None, hist=[]):
    if endy is None:
        endy = image.shape[0]
    if endx is None:
        endx = image.shape[1]

    if (starty, endy, startx, endx) in hist:
        # print('1')
        return hist
    else:
        hist.append((starty, endy, startx, endx))

    # Extract the sub-image for processing
    sub_image = image[starty:endy, startx:endx]

    # Compute projection profiles
    x_profile = projection_by_pixel(sub_image, axis=0)
    y_profile = projection_by_pixel(sub_image, axis=1)

    # Split profiles to find separations
    split_x = split_projection_profile(x_profile, 0, min_gap=min_gap)
    split_y = split_projection_profile(y_profile, 0, min_gap=min_gap)

    # Calculate bounding boxes from splits
    bbox_list = intersection_cut(split_x, split_y)

    # Initialize results and recursively process each bounding box
    for box in bbox_list:
        box_startx, box_starty, box_endx, box_endy = box
        abs_box = (
            startx + box_startx,
            startx + box_endx,
            starty + box_starty,
            starty + box_endy,
        )
        # Recurse into the sub-region
        if box_endx - box_startx > 50 and box_endy - box_starty > 20:
            recur(image, min_gap, *abs_box, hist)
    return hist


def run_xy(image, min_gap=15):
    bbox = recur(image, min_gap, hist=[])  # old : 50
    bbox.pop(0)

    new = set()
    for box in bbox:
        starty, endy, startx, endx = box
        is_valid = True  # Assume the rectangle is valid initially
        for b in bbox:
            sy, ey, sx, ex = b
            # Check if box contains b (but isn't the same rectangle as b)
            if sx >= startx and sy >= starty and ex <= endx and ey <= endy:
                if (sx, sy, ex, ey) != (startx, starty, endx, endy):
                    is_valid = False  # box contains another rectangle
                    break
        if is_valid:  # Add to new if it doesn't contain any other rectangle
            new.add((startx, starty, endx, endy))
    return new
