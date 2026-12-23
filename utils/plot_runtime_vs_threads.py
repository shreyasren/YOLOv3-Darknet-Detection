#!/usr/bin/env python3
"""Plots the files from the runtime_log_file parameter of both nodes."""
import argparse

import pandas as pd
import matplotlib.pyplot as plt

# Load data from CSV files
def load_csv_data(file_path):
    try:
        # Older files don't have a header, and start with the first measurement
        with open(file_path) as file:
            has_header = not file.readline()[:1].isdigit()
        return pd.read_csv(file_path, header=0 if has_header else None)
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        return None

# Plotting function for individual plots
def plot_graph(data, title, xlabel, ylabel):
    if data is not None:
        threads = data.iloc[:, 0].to_numpy()  # Convert to NumPy array
        durations = data.iloc[:, 1].to_numpy()  # Convert to NumPy array
        plt.figure()
        plt.plot(threads, durations, marker='o', linestyle='-', label=title)
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.grid(True)
        plt.legend()

# Combined plot function
def combined_plot(data1, data2, label1, label2):
    if data1 is not None and data2 is not None:
        threads1 = data1.iloc[:, 0].to_numpy()  # Convert to NumPy array
        durations1 = data1.iloc[:, 1].to_numpy()  # Convert to NumPy array
        threads2 = data2.iloc[:, 0].to_numpy()  # Convert to NumPy array
        durations2 = data2.iloc[:, 1].to_numpy()  # Convert to NumPy array
        plt.figure()
        plt.plot(threads1, durations1, marker='o', linestyle='-', label=label1)
        plt.plot(threads2, durations2, marker='x', linestyle='--', label=label2)
        plt.title("Comparison: Runtime vs Threads")
        plt.xlabel("Number of Threads")
        plt.ylabel("Duration (ms)")
        plt.grid(True)
        plt.legend()

# Main script
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('synced_file', help='CSV file of the synced_yolo_data node')
    parser.add_argument('yolo_file', help='CSV file of the yolo_classification node')
    args = parser.parse_args()

    # Load data from the CSV files
    synced_data = load_csv_data(args.synced_file)
    yolo_data = load_csv_data(args.yolo_file)

    # Plot individual graphs
    plot_graph(synced_data, "SyncedYoloData: Runtime vs Threads", "Number of Threads", "Duration (ms)")
    plot_graph(yolo_data, "YoloClassification: Runtime vs Threads", "Number of Threads", "Duration (ms)")

    plt.show()
