import pandas as pd
import os

# Load the CSV data
csv_path = "data/train.csv"
df = pd.read_csv(csv_path)

# Clean and ensure correct types
df["score"] = pd.to_numeric(df["score"], errors="coerce")
df["patient_id"] = pd.to_numeric(df["patient_id"], errors="coerce")
df["tooth_no"] = df["tooth_no"].astype(str)

# Split by view
views = df["view"].unique()
html_outputs = {}

'''
Remove below
'''
views = ['cross']
PREFIX = 'data'

# Create HTML content for each view
for view in views:
    df_view = df[df["view"] == view].copy()
    # df_view.sort_values("score", ascending=False, inplace=True)

    # Separate sandy and jason
    df_sandy = df_view[df_view["image_path"].str.contains("img_sandy")]
    df_jason = df_view[df_view["image_path"].str.contains("img_jason")]

    html = f"<h1>View: {view}</h1><table><tr><th>Sandy</th><th>Jason</th></tr>"
    max_rows = max(len(df_sandy), len(df_jason))
    
    for i in range(max_rows):
        row_sandy = df_sandy.iloc[i] if i < len(df_sandy) else None
        row_jason = df_jason.iloc[i] if i < len(df_jason) else None

        cell_sandy = (f'<div><img src="{os.path.join(PREFIX, row_sandy.image_path)}" width="256"><br>'
                    f'Patient ID: {int(row_sandy.patient_id)}<br>'
                    f'Tooth: {row_sandy.tooth_no}<br>'
                    f'Score: {int(row_sandy.score)}<br>'
                    f'Path: {os.path.join(PREFIX, row_sandy.image_path)}</div>') if row_sandy is not None else ""

        cell_jason = (f'<div><img src="{os.path.join(PREFIX, row_jason.image_path)}" width="256"><br>'
                    f'Patient ID: {int(row_jason.patient_id)}<br>'
                    f'Tooth: {row_jason.tooth_no}<br>'
                    f'Score: {int(row_jason.score)}<br>'
                    f'Path: {os.path.join(PREFIX, row_jason.image_path)}</div>') if row_jason is not None else ""

        html += f"<tr><td style='padding: 20px;'>{cell_sandy}</td><td style='padding: 20px;'>{cell_jason}</td></tr>"

    html += "</table>"
    html_outputs[view] = html

# Save HTML files
output_paths = {}
for view, html in html_outputs.items():
    filename = f"results/vis/vis_{view}.html"
    with open(filename, "w") as f:
        f.write(html)
    output_paths[view] = filename
