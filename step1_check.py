import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

print("Tf version" , tf.__version__)
print("NumPy version" , np.__version__)
print( "GPU availability" , len(tf.config.list_physical_devices('GPU'))>0)