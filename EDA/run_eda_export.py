
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from scipy.stats import chi2_contingency
import os

# Create output directory
output_dir = r"D:\I5\EDA\Adult\EDA\eda-image"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Set plotly renderer to generate static images if needed, but we will use write_image
import plotly.io as pio
pio.templates.default = "plotly_white"

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from scipy.stats import chi2_contingency

# display settings
pd.set_option('display.max_columns', None)

# Load data
df_clean = pd.read_csv(r"D:\I5\EDA\Adult\Clean\adult_cleaned.csv")

df_clean.info()


df_clean.shape

df_clean = df_clean.drop(columns=['fnlwgt'])
df_clean.head()

numerical_cols = [
    'age', 'education-num', 'hours-per-week',
    'capital-gain-log', 'capital-loss-log',
]

categorical_cols = ['workclass', 'marital-status', 'occupation',
                    'relationship', 'race', 'sex', 'income',
                    'native-country']

numerical_cols = ['age', 'education-num', 'hours-per-week',
                  'capital-gain-log', 'capital-loss-log']

# Determine the layout (3 rows x 2 columns)
rows, cols = 3, 2
fig = make_subplots(rows=rows, cols=cols,
                    subplot_titles=numerical_cols)
# Flatten positions for easier iteration
positions = [(r, c) for r in range(1, rows+1) for c in range(1, cols+1)]

for col, (r, c) in zip(numerical_cols, positions):
    hist = go.Histogram(x=df_clean[col], nbinsx=30, name=col)
    fig.add_trace(hist, row=r, col=c)
if len(numerical_cols) < rows*cols:
    for r, c in positions[len(numerical_cols):]:
        fig.update_xaxes(visible=False, row=r, col=c)
        fig.update_yaxes(visible=False, row=r, col=c)

fig.update_layout(height=1200, width=1000, title_text="Distributions of Numerical Columns", showlegend=False)
fig.write_image(f"{output_dir}/plot_1.png", width=1200, height=800)
print(f"Saved plot_1.png")


numerical_cols = ['age', 'education-num', 'hours-per-week',
                  'capital-gain-log', 'capital-loss-log']

# Create 3 rows x 2 columns subplot
rows, cols = 3, 2
fig = make_subplots(rows=rows, cols=cols, subplot_titles=numerical_cols)

# Flatten positions for easier iteration
positions = [(r, c) for r in range(1, rows+1) for c in range(1, cols+1)]

for col, (r, c) in zip(numerical_cols, positions):
    box = go.Box(y=df_clean[col], name=col, boxpoints='outliers')
    fig.add_trace(box, row=r, col=c)

# Hide empty subplots
if len(numerical_cols) < rows*cols:
    for r, c in positions[len(numerical_cols):]:
        fig.update_xaxes(visible=False, row=r, col=c)
        fig.update_yaxes(visible=False, row=r, col=c)

fig.update_layout(height=1200, width=1000, title_text="Boxplots of Numerical Columns", showlegend=False)
fig.write_image(f"{output_dir}/plot_2.png", width=1200, height=800)
print(f"Saved plot_2.png")


fig = px.histogram(
    df_clean,
    x='age',
    nbins=30,
    marginal=None,   # no extra rug or boxplot
    histnorm='density',  # normalize to show density
    title='Density Plot of Age'
)

# Add a smooth density line
fig.update_traces(
    cumulative_enabled=False,
    marker_color='lightblue',
    opacity=0.7
)

fig.update_layout(
    xaxis_title='Age',
    yaxis_title='Density',
    bargap=0.1
)

fig.write_image(f"{output_dir}/plot_3.png", width=1200, height=800)
print(f"Saved plot_3.png")


skew_value = df_clean['age'].skew()
print(f"Skewness of age: {skew_value:.2f}")



fig = px.box(
    df_clean,
    x='age',
    points='outliers',  # show outliers like Seaborn
    title='Boxplot of Age'
)

fig.update_layout(
    xaxis_title='Age',
    yaxis_title='',  # Boxplot only horizontal, y-axis not needed
    width=600,
    height=400
)

fig.write_image(f"{output_dir}/plot_4.png", width=1200, height=800)
print(f"Saved plot_4.png")

fig = px.histogram(
    df_clean,
    x='education-num',
    nbins=30,
    marginal=None,   # no extra rug or boxplot
    histnorm='density',  # normalize to show density
    title='Density Plot of education-num'
)

# Add a smooth density line
fig.update_traces(
    cumulative_enabled=False,
    marker_color='lightblue',
    opacity=0.7
)

fig.update_layout(
    xaxis_title='education-num',
    yaxis_title='Density',
    bargap=0.1
)

fig.write_image(f"{output_dir}/plot_5.png", width=1200, height=800)
print(f"Saved plot_5.png")

fig = px.box(
    df_clean,
    x='education-num',
    points='outliers',  # show outliers like Seaborn
    title='Boxplot of education-num'
)

fig.update_layout(
    xaxis_title='education-num',
    yaxis_title='',  # Boxplot only horizontal, y-axis not needed
    width=600,
    height=400
)

fig.write_image(f"{output_dir}/plot_6.png", width=1200, height=800)
print(f"Saved plot_6.png")

Capitallog_cols = ['capital-gain-log', 'capital-loss-log']
df_long = df_clean[Capitallog_cols].melt(var_name='Asset Type', value_name='Asset Value')

# Create boxplot
fig = px.box(
    df_long,
    x='Asset Type',
    y='Asset Value',
    points='outliers',  # show outliers like Seaborn
    title='Boxplots of Asset Values'
)

fig.update_layout(
    xaxis_title='Asset Type',
    yaxis_title='Asset Value',
    width=1000,
    height=500,
    xaxis_tickangle=20
)

fig.write_image(f"{output_dir}/plot_7.png", width=1200, height=800)
print(f"Saved plot_7.png")


fig = px.histogram(
    df_clean,
    x='hours-per-week',
    nbins=30,
    marginal=None,   # no extra rug or boxplot
    histnorm='density',  # normalize to show density
    title='Density Plot of hours-per-week'
)

# Add a smooth density line
fig.update_traces(
    cumulative_enabled=False,
    marker_color='lightblue',
    opacity=0.7
)

fig.update_layout(
    xaxis_title='hours-per-week',
    yaxis_title='Density',
    bargap=0.1
)

fig.write_image(f"{output_dir}/plot_8.png", width=1200, height=800)
print(f"Saved plot_8.png")

fig = px.box(
    df_clean,
    x='hours-per-week',
    points='outliers',  # show outliers like Seaborn
    title='Boxplot of hours-per-week'
)

fig.update_layout(
    xaxis_title='hours-per-week',
    yaxis_title='',  # Boxplot only horizontal, y-axis not needed
    width=600,
    height=400
)

fig.write_image(f"{output_dir}/plot_9.png", width=1200, height=800)
print(f"Saved plot_9.png")

# Directly use value_counts for x and y
counts = df_clean['income'].value_counts()

fig = px.bar(
    x=counts.index,  # categories
    y=counts.values,  # counts
    text=counts.values,
    title='Distribution of Income'
)

fig.update_layout(
    xaxis_title='Income',
    yaxis_title='Count',
    xaxis_tickangle=45,
    width=800,
    height=500
)

fig.write_image(f"{output_dir}/plot_10.png", width=1200, height=800)
print(f"Saved plot_10.png")

fig = px.box(
    df_clean,
    x='income',
    y='age',
    points='outliers',  # show outliers like Seaborn
    title='Age Distribution by Income'
)

fig.update_layout(
    xaxis_title='Income',
    yaxis_title='Age',
    width=800,
    height=500
)

fig.write_image(f"{output_dir}/plot_11.png", width=1200, height=800)
print(f"Saved plot_11.png")

fig = px.box(
    df_clean,
    x='income',
    y='education-num',
    points='outliers',  # show outliers like Seaborn
    title='education-num Distribution by Income'
)

fig.update_layout(
    xaxis_title='Income',
    yaxis_title='education-num',
    width=800,
    height=500
)

fig.write_image(f"{output_dir}/plot_12.png", width=1200, height=800)
print(f"Saved plot_12.png")

fig = px.box(
    df_clean,
    x='income',
    y='hours-per-week',
    points='outliers',  # show outliers like Seaborn
    title='hours-per-week Distribution by Income'
)

fig.update_layout(
    xaxis_title='Income',
    yaxis_title='hours-per-week',
    width=800,
    height=500
)

fig.write_image(f"{output_dir}/plot_13.png", width=1200, height=800)
print(f"Saved plot_13.png")

Capitallog_cols = ['capital-gain-log', 'capital-loss-log']

# Melt the dataframe to long format
df_long = df_clean.melt(
    id_vars='income',
    value_vars=Capitallog_cols,
    var_name='Asset',
    value_name='Value'
)

# Create boxplots with facets
fig = px.box(
    df_long,
    x='income',
    y='Value',
    color='income',  # optional: color by income
    facet_col='Asset',  # one subplot per numeric column
    points='outliers',  # show outliers
    title='Capital Values vs Income'
)

fig.update_layout(
    xaxis_title='Income',
    yaxis_title='Value',
    width=1200,
    height=500,
    showlegend=False
)

fig.write_image(f"{output_dir}/plot_14.png", width=1200, height=800)
print(f"Saved plot_14.png")


numerical_cols = df_clean.select_dtypes(include='number').columns

# Compute correlation matrix
corr = df_clean[numerical_cols].corr()

# Plot heatmap using Plotly
fig = px.imshow(
    corr,
    text_auto=True,      # show correlation values
    color_continuous_scale='RdBu_r',
    title='Correlation Matrix of Numerical Columns',
    aspect="auto"
)

fig.update_layout(
    width=800,
    height=700,
    xaxis_title='',
    yaxis_title='',
)

fig.write_image(f"{output_dir}/plot_15.png", width=1200, height=800)
print(f"Saved plot_15.png")


# Select numerical columns
numerical_cols = df_clean.select_dtypes(include='number').columns

# Plot pairplot
sns.pairplot(df_clean[numerical_cols])
plt.suptitle('Pair Plot of Numerical Columns', y=1.02)  # Adjust title position
plt.savefig(f"{output_dir}/plot_16.png", bbox_inches="tight")
plt.close()
print(f"Saved plot_16.png")

categorical_cols = ['workclass', 'marital-status', 'occupation',
                    'relationship', 'race', 'sex', 'income',
                    'native-country']

# Define subplot layout (4 rows x 2 columns)
rows, cols = 4, 2
fig = make_subplots(rows=rows, cols=cols, subplot_titles=categorical_cols)

# Flatten positions for iteration
positions = [(r, c) for r in range(1, rows+1) for c in range(1, cols+1)]

for col, (r, c) in zip(categorical_cols, positions):
    counts = df_clean[col].value_counts()
    fig.add_trace(
        go.Bar(x=counts.index, y=counts.values, name=col, text=counts.values, textposition='auto'),
        row=r,
        col=c
    )
    # Rotate x-axis labels
    fig.update_xaxes(tickangle=45, row=r, col=c)

# Hide empty subplots (if any)
if len(categorical_cols) < rows*cols:
    for r, c in positions[len(categorical_cols):]:
        fig.update_xaxes(visible=False, row=r, col=c)
        fig.update_yaxes(visible=False, row=r, col=c)

fig.update_layout(
    height=1800,
    width=1200,
    title_text='Categorical Column Distributions',
    showlegend=False
)

fig.write_image(f"{output_dir}/plot_17.png", width=1200, height=800)
print(f"Saved plot_17.png")


df = df_clean.copy()

# List of categorical columns to encode
categorical_cols = ['workclass', 'marital-status', 'occupation',
                    'relationship', 'race', 'sex', 'income', 'native-country']

# Encode categorical columns
for col in categorical_cols:
    df[col] = df[col].astype('category').cat.codes

# Compute correlation matrix
corr_matrix = df.corr()

# Plot heatmap using Plotly
fig = px.imshow(
    corr_matrix,
    text_auto=True,          # show correlation values
    color_continuous_scale='RdBu_r',
    title='Correlation Heatmap of All Columns',
    aspect="auto"
)

fig.update_layout(
    width=1000,
    height=900,
    xaxis_title='',
    yaxis_title='',
)

fig.write_image(f"{output_dir}/plot_18.png", width=1200, height=800)
print(f"Saved plot_18.png")

fig = px.histogram(
    df_clean,
    x='workclass',
    color='income',
    barmode='stack',
    title='Workclass vs Income (Stacked Bar Chart)'
)

fig.update_layout(
    xaxis_title='Workclass',
    yaxis_title='Count',
    xaxis_tickangle=45,
    width=900,
    height=500
)

fig.write_image(f"{output_dir}/plot_19.png", width=1200, height=800)
print(f"Saved plot_19.png")

fig = px.histogram(
    df_clean,
    x='marital-status',
    color='income',
    barmode='stack',
    title='Marital Status vs Income'
)

fig.update_layout(
    xaxis_title='Marital Status',
    yaxis_title='Count',
    xaxis_tickangle=45,
    width=900,
    height=500
)

fig.write_image(f"{output_dir}/plot_20.png", width=1200, height=800)
print(f"Saved plot_20.png")

fig = px.histogram(
    df_clean,
    x='occupation',
    color='income',
    barmode='stack',
    title='Occupation vs Income'
)

fig.update_layout(
    xaxis_title='Occupation',
    yaxis_title='Count',
    xaxis_tickangle=45,
    width=900,
    height=500
)

fig.write_image(f"{output_dir}/plot_21.png", width=1200, height=800)
print(f"Saved plot_21.png")

fig = px.histogram(
    df_clean,
    x='race',
    color='income',
    barmode='stack',
    title='Race vs Income'
)

fig.update_layout(
    xaxis_title='Race',
    yaxis_title='Count',
    xaxis_tickangle=45,
    width=900,
    height=500
)

fig.write_image(f"{output_dir}/plot_22.png", width=1200, height=800)
print(f"Saved plot_22.png")

fig = px.histogram(
    df_clean,
    x='sex',
    color='income',
    barmode='stack',
    title='Sex vs Income'
)

fig.update_layout(
    xaxis_title='Sex',
    yaxis_title='Count',
    xaxis_tickangle=45,
    width=900,
    height=500
)

fig.write_image(f"{output_dir}/plot_23.png", width=1200, height=800)
print(f"Saved plot_23.png")

# Get top 5 countries by frequency
top_5_countries = df_clean['native-country'].value_counts().head(5).index
# Filter dataframe
df_top5 = df_clean[df_clean['native-country'].isin(top_5_countries)]
fig = px.histogram(
    df_top5,
    x='native-country',
    color='income',
    barmode='stack',
    title='Top 5 Native Countries vs Income'
)

fig.update_layout(
    xaxis_title='Native Country',
    yaxis_title='Count',
    xaxis_tickangle=45,
    width=900,
    height=500
)

fig.write_image(f"{output_dir}/plot_24.png", width=1200, height=800)
print(f"Saved plot_24.png")


categorical_cols = ['workclass', 'marital-status', 'occupation',
                    'relationship', 'race', 'sex', 'native-country']

# Store results
chi2_results = []

for col in categorical_cols:
    contingency_table = pd.crosstab(df_clean[col], df_clean['income'])
    chi2, p, dof, ex = chi2_contingency(contingency_table)
    chi2_results.append({'Feature': col, 'Chi2': chi2, 'p-value': p})

results_df = pd.DataFrame(chi2_results)
results_df.sort_values('p-value', inplace=True)
results_df

