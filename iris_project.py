import tkinter as tk
from tkinter import ttk, messagebox

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


# ==============================
# LOAD IRIS DATASET
# ==============================

iris = load_iris()

X = iris.data
y = iris.target

df = pd.DataFrame(
    X,
    columns=[
        "Sepal Length",
        "Sepal Width",
        "Petal Length",
        "Petal Width"
    ]
)

df["Species"] = iris.target_names[y]


# ==============================
# TRAIN MACHINE LEARNING MODEL
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred) * 100


# ==============================
# GUI COLORS
# ==============================

BG = "#07152E"
CARD = "#0D2450"
BLUE = "#087CF0"
LIGHT_BLUE = "#168BFF"
CYAN = "#00D9FF"
WHITE = "#FFFFFF"
GREY = "#A9C7E8"
GREEN = "#00E6B8"


# ==============================
# MAIN WINDOW
# ==============================

root = tk.Tk()

root.title("Iris Flower Classification System")
root.geometry("1100x750")
root.configure(bg=BG)
root.minsize(900, 650)


# ==============================
# HEADER
# ==============================

header = tk.Frame(root, bg=BG)
header.pack(fill="x", padx=25, pady=(20, 10))

title = tk.Label(
    header,
    text="IRIS FLOWER CLASSIFIER",
    font=("Arial", 25, "bold"),
    fg=WHITE,
    bg=BG
)
title.pack(anchor="w")

subtitle = tk.Label(
    header,
    text="Machine Learning  •  Classification  •  Data Analytics",
    font=("Arial", 11),
    fg=CYAN,
    bg=BG
)
subtitle.pack(anchor="w", pady=5)


# ==============================
# TOP STATISTICS
# ==============================

stats_frame = tk.Frame(root, bg=BG)
stats_frame.pack(fill="x", padx=25, pady=10)


def create_stat_card(parent, heading, value):
    card = tk.Frame(
        parent,
        bg=CARD,
        padx=20,
        pady=15
    )

    card.pack(side="left", fill="both", expand=True, padx=5)

    tk.Label(
        card,
        text=heading,
        font=("Arial", 10, "bold"),
        fg=GREY,
        bg=CARD
    ).pack(anchor="w")

    value_label = tk.Label(
        card,
        text=value,
        font=("Arial", 22, "bold"),
        fg=CYAN,
        bg=CARD
    )

    value_label.pack(anchor="w", pady=5)

    return value_label


create_stat_card(stats_frame, "TOTAL FLOWERS", "150")
create_stat_card(stats_frame, "SPECIES", "3")

accuracy_label = create_stat_card(
    stats_frame,
    "MODEL ACCURACY",
    f"{accuracy:.2f}%"
)


# ==============================
# MAIN CONTENT
# ==============================

content = tk.Frame(root, bg=BG)
content.pack(fill="both", expand=True, padx=25, pady=10)

content.columnconfigure(0, weight=1)
content.columnconfigure(1, weight=1)
content.rowconfigure(0, weight=1)


# ==============================
# FLOWER MEASUREMENTS
# ==============================

input_frame = tk.Frame(
    content,
    bg=CARD,
    padx=20,
    pady=20
)

input_frame.grid(
    row=0,
    column=0,
    sticky="nsew",
    padx=(0, 10)
)

tk.Label(
    input_frame,
    text="Flower Measurements",
    font=("Arial", 17, "bold"),
    fg=WHITE,
    bg=CARD
).pack(anchor="w", pady=(0, 15))


measurement_names = [
    "Sepal Length (cm)",
    "Sepal Width (cm)",
    "Petal Length (cm)",
    "Petal Width (cm)"
]

entries = []


def create_input(label_text):
    tk.Label(
        input_frame,
        text=label_text,
        font=("Arial", 10),
        fg=CYAN,
        bg=CARD
    ).pack(anchor="w", pady=(8, 4))

    entry = tk.Entry(
        input_frame,
        font=("Arial", 13),
        bg=BLUE,
        fg=WHITE,
        insertbackground=WHITE,
        relief="flat",
        bd=0
    )

    entry.pack(fill="x", ipady=9)

    entries.append(entry)


for name in measurement_names:
    create_input(name)


# ==============================
# PREDICTION RESULT
# ==============================

result_frame = tk.Frame(
    content,
    bg=CARD,
    padx=20,
    pady=20
)

result_frame.grid(
    row=0,
    column=1,
    sticky="nsew",
    padx=(10, 0)
)

tk.Label(
    result_frame,
    text="Prediction Result",
    font=("Arial", 17, "bold"),
    fg=WHITE,
    bg=CARD
).pack(anchor="w")


result_label = tk.Label(
    result_frame,
    text="Ready to predict",
    font=("Arial", 25, "bold"),
    fg=CYAN,
    bg=CARD,
    wraplength=350
)

result_label.pack(expand=True)

confidence_label = tk.Label(
    result_frame,
    text="Enter measurements and click Predict",
    font=("Arial", 11),
    fg=GREY,
    bg=CARD,
    justify="center"
)

confidence_label.pack(pady=15)


# ==============================
# PREDICT FLOWER FUNCTION
# ==============================

def predict_flower():

    try:
        values = []

        for entry in entries:

            value = entry.get().strip()

            if value == "":
                messagebox.showwarning(
                    "Missing Input",
                    "Please enter all four flower measurements."
                )
                return

            number = float(value)

            if number <= 0:
                messagebox.showwarning(
                    "Invalid Input",
                    "Measurements must be greater than zero."
                )
                return

            values.append(number)

        features = [values]

        prediction = model.predict(features)[0]

        probabilities = model.predict_proba(features)[0]

        species_name = iris.target_names[prediction]

        confidence = probabilities[prediction] * 100

        result_label.config(
            text=species_name.upper(),
            fg=GREEN
        )

        confidence_label.config(
            text=(
                f"Prediction Confidence: {confidence:.2f}%\n"
                f"Model Accuracy: {accuracy:.2f}%"
            )
        )

    except ValueError:

        messagebox.showerror(
            "Invalid Input",
            "Please enter valid numbers in all four fields."
        )


# ==============================
# RESET FUNCTION
# ==============================

def reset_fields():

    for entry in entries:
        entry.delete(0, tk.END)

    result_label.config(
        text="Ready to predict",
        fg=CYAN
    )

    confidence_label.config(
        text="Enter measurements and click Predict"
    )


# ==============================
# SPECIES DISTRIBUTION
# ==============================

def show_species_distribution():

    counts = df["Species"].value_counts()

    plt.figure(figsize=(8, 5))

    counts.reindex(iris.target_names).plot(
        kind="bar",
        color=["#087CF0", "#00A6C8", "#00B894"]
    )

    plt.title("Iris Species Distribution")
    plt.xlabel("Species")
    plt.ylabel("Number of Flowers")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.show()


# ==============================
# CONFUSION MATRIX
# ==============================

def show_confusion_matrix():

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=iris.target_names,
        yticklabels=iris.target_names
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Species")
    plt.ylabel("Actual Species")
    plt.tight_layout()

    plt.show()


# ==============================
# CORRELATION HEATMAP
# ==============================

def show_correlation():

    correlation = df.iloc[:, :4].corr()

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        fmt=".2f"
    )

    plt.title("Iris Dataset Correlation Heatmap")
    plt.tight_layout()

    plt.show()


# ==============================
# DATASET SUMMARY
# ==============================

def show_dataset():

    window = tk.Toplevel(root)

    window.title("Iris Dataset Information")
    window.geometry("850x500")
    window.configure(bg=BG)

    tk.Label(
        window,
        text="Dataset Summary",
        font=("Arial", 20, "bold"),
        fg=WHITE,
        bg=BG
    ).pack(pady=15)

    summary = df.iloc[:, :4].describe().round(2)

    table_frame = tk.Frame(window, bg=BG)
    table_frame.pack(fill="both", expand=True, padx=15, pady=10)

    columns = ["Statistic"] + list(summary.columns)

    table = ttk.Treeview(
        table_frame,
        columns=columns,
        show="headings"
    )

    for column in columns:

        table.heading(
            column,
            text=column
        )

        table.column(
            column,
            width=150,
            anchor="center"
        )

    for index, row in summary.iterrows():

        table.insert(
            "",
            "end",
            values=[index] + list(row)
        )

    table.pack(fill="both", expand=True)


# ==============================
# BUTTONS
# ==============================

button_frame = tk.Frame(root, bg=BG)
button_frame.pack(fill="x", padx=25, pady=15)


def create_button(text, command, color=BLUE):

    button = tk.Button(
        button_frame,
        text=text,
        command=command,
        font=("Arial", 10, "bold"),
        bg=color,
        fg=WHITE,
        activebackground=LIGHT_BLUE,
        activeforeground=WHITE,
        relief="flat",
        cursor="hand2",
        padx=15,
        pady=12
    )

    button.pack(
        side="left",
        padx=5,
        pady=5
    )


create_button(
    "Predict Flower",
    predict_flower,
    GREEN
)

create_button(
    "Reset",
    reset_fields
)

create_button(
    "Species Distribution",
    show_species_distribution
)

create_button(
    "Confusion Matrix",
    show_confusion_matrix
)

create_button(
    "Correlation",
    show_correlation
)

create_button(
    "Dataset",
    show_dataset
)


# ==============================
# FOOTER
# ==============================

footer = tk.Label(
    root,
    text="Iris Classification System  |  Machine Learning Project",
    font=("Arial", 10),
    fg=GREY,
    bg=BG
)

footer.pack(pady=(0, 15))


# ==============================
# START APPLICATION
# ==============================

# Input fields are empty when the application starts.
# Prediction runs ONLY when the user clicks Predict Flower.

root.mainloop()