"""
========================================================
 PROJECT 1: Sales Analytics Dashboard
 Tools: Python (Pandas, NumPy, Matplotlib, Seaborn)
 Author: Himanshu Saxena
========================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────
# STEP 1: Generate Realistic Sample Sales Data
# ──────────────────────────────────────────────

np.random.seed(42)

regions     = ['North', 'South', 'East', 'West']
products    = ['Laptop', 'Mobile', 'Tablet', 'Headphones', 'Smartwatch']
categories  = {'Laptop': 'Electronics', 'Mobile': 'Electronics',
               'Tablet': 'Electronics', 'Headphones': 'Accessories',
               'Smartwatch': 'Accessories'}
base_prices = {'Laptop': 55000, 'Mobile': 20000, 'Tablet': 30000,
               'Headphones': 3000, 'Smartwatch': 8000}

n = 1000
start = datetime(2023, 1, 1)

dates      = [start + timedelta(days=int(d)) for d in np.random.randint(0, 365, n)]
regions_   = np.random.choice(regions, n)
products_  = np.random.choice(products, n)
quantities = np.random.randint(1, 10, n)
discounts  = np.round(np.random.choice([0, 0.05, 0.10, 0.15, 0.20], n), 2)

unit_prices = np.array([base_prices[p] * np.random.uniform(0.95, 1.05)
                        for p in products_])
revenues    = np.round(unit_prices * quantities * (1 - discounts), 2)
costs       = np.round(unit_prices * quantities * np.random.uniform(0.55, 0.65, n), 2)
profits     = np.round(revenues - costs, 2)

df = pd.DataFrame({
    'Date':       dates,
    'Region':     regions_,
    'Product':    products_,
    'Category':   [categories[p] for p in products_],
    'Quantity':   quantities,
    'Unit_Price': np.round(unit_prices, 2),
    'Discount':   discounts,
    'Revenue':    revenues,
    'Cost':       costs,
    'Profit':     profits
})

df['Month']        = df['Date'].dt.to_period('M')
df['Month_Name']   = df['Date'].dt.strftime('%b')
df['Month_Num']    = df['Date'].dt.month
df['Quarter']      = df['Date'].dt.to_period('Q').astype(str)
df['Profit_Margin']= np.round((df['Profit'] / df['Revenue']) * 100, 2)

# ──────────────────────────────────────────────
# STEP 2: Data Cleaning & Validation
# ──────────────────────────────────────────────

print("=" * 55)
print("  SALES ANALYTICS DASHBOARD — DATA SUMMARY")
print("=" * 55)
print(f"  Total Records    : {len(df):,}")
print(f"  Date Range       : {df['Date'].min().date()} → {df['Date'].max().date()}")
print(f"  Total Revenue    : ₹{df['Revenue'].sum():,.0f}")
print(f"  Total Profit     : ₹{df['Profit'].sum():,.0f}")
print(f"  Avg Profit Margin: {df['Profit_Margin'].mean():.1f}%")
print(f"  Missing Values   : {df.isnull().sum().sum()}")
print("=" * 55)

# ──────────────────────────────────────────────
# STEP 3: Key Aggregations (SQL-style Analysis)
# ──────────────────────────────────────────────

# Monthly trend
monthly = (df.groupby(['Month_Num', 'Month_Name'])
             .agg(Revenue=('Revenue','sum'), Profit=('Profit','sum'), Orders=('Revenue','count'))
             .reset_index()
             .sort_values('Month_Num'))

# Regional performance
regional = (df.groupby('Region')
              .agg(Revenue=('Revenue','sum'), Profit=('Profit','sum'),
                   Orders=('Revenue','count'), Avg_Margin=('Profit_Margin','mean'))
              .reset_index()
              .sort_values('Revenue', ascending=False))

# Top products
product_perf = (df.groupby('Product')
                  .agg(Revenue=('Revenue','sum'), Profit=('Profit','sum'),
                       Units=('Quantity','sum'), Avg_Margin=('Profit_Margin','mean'))
                  .reset_index()
                  .sort_values('Revenue', ascending=False))

# Quarterly summary
quarterly = (df.groupby('Quarter')
               .agg(Revenue=('Revenue','sum'), Profit=('Profit','sum'))
               .reset_index())

# ──────────────────────────────────────────────
# STEP 4: Dashboard Visualization
# ──────────────────────────────────────────────

plt.style.use('seaborn-v0_8-whitegrid')
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B']

fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor('#F8F9FA')
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# Title
fig.suptitle('📊 Sales Analytics Dashboard — 2023',
             fontsize=22, fontweight='bold', y=0.98, color='#1a1a2e')

# ── Chart 1: Monthly Revenue & Profit Trend ──
ax1 = fig.add_subplot(gs[0, :2])
ax1.plot(monthly['Month_Name'], monthly['Revenue']/1e6, marker='o',
         color='#2E86AB', linewidth=2.5, label='Revenue', markersize=6)
ax1.plot(monthly['Month_Name'], monthly['Profit']/1e6, marker='s',
         color='#F18F01', linewidth=2.5, label='Profit', markersize=6)
ax1.fill_between(range(len(monthly)), monthly['Revenue']/1e6, alpha=0.1, color='#2E86AB')
ax1.set_title('Monthly Revenue vs Profit Trend', fontweight='bold', fontsize=13)
ax1.set_ylabel('Amount (₹ Millions)')
ax1.set_xticks(range(len(monthly)))
ax1.set_xticklabels(monthly['Month_Name'])
ax1.legend()
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'₹{x:.1f}M'))

# ── Chart 2: Revenue by Region (Pie) ──
ax2 = fig.add_subplot(gs[0, 2])
wedges, texts, autotexts = ax2.pie(
    regional['Revenue'], labels=regional['Region'],
    autopct='%1.1f%%', colors=colors, startangle=90,
    wedgeprops=dict(edgecolor='white', linewidth=2))
for at in autotexts:
    at.set_fontsize(9)
ax2.set_title('Revenue by Region', fontweight='bold', fontsize=13)

# ── Chart 3: Top Products by Revenue ──
ax3 = fig.add_subplot(gs[1, :2])
bars = ax3.barh(product_perf['Product'], product_perf['Revenue']/1e6,
                color=colors, edgecolor='white', linewidth=1.5)
ax3.set_title('Top Products by Revenue', fontweight='bold', fontsize=13)
ax3.set_xlabel('Revenue (₹ Millions)')
ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'₹{x:.1f}M'))
for bar, val in zip(bars, product_perf['Revenue']/1e6):
    ax3.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
             f'₹{val:.2f}M', va='center', fontsize=9, color='#333')

# ── Chart 4: Regional Profit Margin ──
ax4 = fig.add_subplot(gs[1, 2])
bar_colors = ['#2E86AB' if m == regional['Avg_Margin'].max() else '#A8DADC'
              for m in regional['Avg_Margin']]
bars2 = ax4.bar(regional['Region'], regional['Avg_Margin'],
                color=bar_colors, edgecolor='white', linewidth=1.5)
ax4.set_title('Avg Profit Margin by Region', fontweight='bold', fontsize=13)
ax4.set_ylabel('Profit Margin (%)')
for bar, val in zip(bars2, regional['Avg_Margin']):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{val:.1f}%', ha='center', fontsize=10, fontweight='bold')

# ── Chart 5: Monthly Orders Volume ──
ax5 = fig.add_subplot(gs[2, :2])
ax5.bar(monthly['Month_Name'], monthly['Orders'],
        color=['#2E86AB' if o == monthly['Orders'].max() else '#ADB5BD'
               for o in monthly['Orders']],
        edgecolor='white', linewidth=1.5)
ax5.set_title('Monthly Order Volume', fontweight='bold', fontsize=13)
ax5.set_ylabel('Number of Orders')
for i, val in enumerate(monthly['Orders']):
    ax5.text(i, val + 1, str(val), ha='center', fontsize=9)

# ── Chart 6: KPI Summary Box ──
ax6 = fig.add_subplot(gs[2, 2])
ax6.axis('off')
ax6.set_facecolor('#E8F4FD')
kpis = [
    ('💰 Total Revenue',  f"₹{df['Revenue'].sum()/1e6:.2f}M"),
    ('📈 Total Profit',   f"₹{df['Profit'].sum()/1e6:.2f}M"),
    ('🛒 Total Orders',   f"{len(df):,}"),
    ('📦 Units Sold',     f"{df['Quantity'].sum():,}"),
    ('📊 Avg Margin',     f"{df['Profit_Margin'].mean():.1f}%"),
    ('🏆 Top Product',    product_perf.iloc[0]['Product']),
    ('🌍 Top Region',     regional.iloc[0]['Region']),
]
ax6.set_title('KPI Summary', fontweight='bold', fontsize=13, pad=10)
for i, (label, value) in enumerate(kpis):
    y = 0.88 - i * 0.13
    ax6.text(0.05, y, label, transform=ax6.transAxes, fontsize=10, color='#555')
    ax6.text(0.95, y, value, transform=ax6.transAxes, fontsize=11,
             fontweight='bold', color='#1a1a2e', ha='right')
    if i < len(kpis) - 1:
        line = plt.Line2D([0.02, 0.98], [y - 0.045, y - 0.045],
                          transform=ax6.transAxes, color='#DEE2E6', linewidth=0.8)
        ax6.add_line(line)

plt.savefig('sales_dashboard.png',
            dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
print("\n✅ Dashboard saved: sales_dashboard.png")

# ──────────────────────────────────────────────
# STEP 5: Print Insights
# ──────────────────────────────────────────────

print("\n📋 TOP REGIONAL PERFORMANCE:")
print(regional[['Region','Revenue','Profit','Orders','Avg_Margin']].to_string(index=False))

print("\n📋 PRODUCT PERFORMANCE:")
print(product_perf[['Product','Revenue','Profit','Units','Avg_Margin']].to_string(index=False))

best_month = monthly.loc[monthly['Revenue'].idxmax()]
print(f"\n🏆 Best Month : {best_month['Month_Name']} "
      f"(Revenue: ₹{best_month['Revenue']/1e6:.2f}M)")

plt.show()
