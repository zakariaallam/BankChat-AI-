from matplotlib.figure import Figure


def save_curves(history, directory):
    figure = Figure(figsize=(9, 5), layout="constrained")
    axes = figure.subplots()
    for key, label in (("loss", "Entraînement"), ("eval_loss", "Validation")):
        points = [(entry["step"], entry[key]) for entry in history if key in entry]
        if points:
            steps, losses = zip(*points)
            axes.plot(steps, losses, marker=".", label=label)
    axes.set(xlabel="Étape", ylabel="Loss", title="QLoRA")
    axes.grid(alpha=0.2)
    axes.legend()
    figure.savefig(directory / "loss.png", dpi=150)
