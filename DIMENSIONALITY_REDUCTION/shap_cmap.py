import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

red_blue = LinearSegmentedColormap.from_list(
    "red_blue", ["#008bfb", "#ff0051"]  # blue (low) -> red (high)
)

# use it anywhere a cmap is accepted

if __name__ == "__main__":
    x = np.random.normal(size=1000)
    plt.scatter(x, x, c=x, cmap=red_blue)
    plt.colorbar()
    plt.show()