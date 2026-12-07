import matplotlib.pyplot as plt
from pathlib import Path

def save_fig(path:Path, name:str)->None:
    plt.show()
    plt.savefig(path / f"{name}.png")