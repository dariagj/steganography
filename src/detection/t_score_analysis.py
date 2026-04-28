"""
Worker : Nikolas Zouros

T-test for detection analysis

The two sample T-test is used to compare and test wether encryption of the payload
actually matters for the detection of the payload

Two sample t-test is used, because we want to compare wether the means of two
different groups (encrypted vs non-encrypted) differ significantly
or they are relatively similar
"""

import math
from PIL import Image
import numpy as np
from scipy import stats


def t_test(image_a :Image.Image, image_b :Image.Image) -> bool:
    """
    Returns a boolean, denoting wether the is a significant difference between the images or not:
        - True, if the difference is significant, null hypothesis rejected
        - False, if the difference is insignificant, null hypothesis accepted

    image_a -> encrypted payload
    image_b -> non-encrypted payload

    Initialising a hypothesis (a significance level a), and based on the findigs (the p value)
    the algorithm rejects or accepts the hypothesist 
    
    The algorithm is using the mean of the byte streams of each image for the calculations
    """

    """
    ----- steps ------
    1. for both images, gather all the bytes
    2. take the bytes and calculate the mean
    3. compute the variance for each image
    4. compute the standard error SE
    5. compute t-value
    6. determine degress of freedom: roughly df ~ n1 + n2 - 2 
    7. build a t-value/df table for matching t+df -> p-value 
    8. based on the chosen significance level a, compare a>p and reject or accept the hypothesis
    """

    if image_a.size != image_b.size or image_a.mode != image_b.mode:
        raise ValueError(f"Images must have same size and mode. "
                         f"Got {image_a.size}/{image_a.mode} vs {image_b.size}/{image_b.mode}")

    a = 0.005

    "get the bytes for the images in an np array"
    bytes_a = np.frombuffer(image_a.tobytes(), dtype = np.uint8)
    n_a = len(bytes_a)
    mean_a = bytes_a.mean()

    bytes_b = np.frombuffer(image_b.tobytes(), dtype = np.uint8)
    n_b = len(bytes_b)
    mean_b = bytes_b.mean()

    "Calculate the variance for each image"
    s_A = np.var(bytes_a, ddof=1)
    s_B = np.var(bytes_b, ddof=1)

    SE = math.sqrt((s_A/n_a) + (s_B/n_b))

    t_value = (mean_a - mean_b)/SE

    df = n_a + n_b - 2

    p = find_p_value(t_value, df)    

    return a>p

def find_p_value(t: float, df: int) -> float:
    """
    Helper function to assist with p value matching given a t value and degrees of freedom
    The p value experiment is two-tailed, since we are looking for any difference

    Uses stats from scipy library
    """
    return 2 * (1 - stats.t.cdf(abs(t), df))