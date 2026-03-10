# -*- coding: utf-8 -*-
"""
Supply Chain Intelligent Web Chatbot (Flask)
Understands FREE-FORM questions and generates narrative summaries from data.
Covers 3 modules:
  1. Inventory Health  2. Demand Forecast  3. Supplier Performance
"""

from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import os, re
from datetime import datetime, timedelta

app = Flask(__name__)

# ── Global data store ────────────────────────────────────────────────────────
inv_df  = None
dem_df  = None
sup_df  = None
log_df  = None
sup_agg = None

# ── Data loading ─────────────────────────────────────────────────────────────

def load_data():
    global inv_df, dem_df, sup_df, log_df, sup_agg
    try:
        file_path = os.path.join(os.path.dirname(__file__), "data", "sales_data.xlsx")
        
        # Load data from the Excel file
        inv_df = pd.read_excel(file_path, sheet_name='Inventory')
        dem_df = pd.read_excel(file_path, sheet_name='Demand_Forecast')
        sup_df = pd.read_excel(file_path, sheet_name='Supplier_Perf')
        log_df = pd.read_excel(file_path, sheet_name='Logistics_Cost')
        dem_df['Date'] = pd.to_datetime(dem_df['Date'])
        _build_supplier_scores()
        print("[OK] Data loaded successfully.")
    except Exception as e:
        print(f"[WARN] Load failed ({e}) -- using demo data.")
        _demo_data()

def _build_supplier_scores():
    global sup_agg
    agg = sup_df.groupby('Supplier').agg(
        Avg_OTIF           = ('OTIF_Rate',           'mean'),
        Avg_Defect_Rate    = ('Defect_Rate_Pct',      'mean'),
        Avg_Return_Rate    = ('Return_Rate_Pct',       'mean'),
        Avg_Complaint_Rate = ('Complaint_Rate_Pct',    'mean'),
        Avg_Transit_Damage = ('Transit_Damage_Pct',    'mean'),
        Avg_Price_Index    = ('Price_Index',           'mean'),
        Avg_Lead_Time      = ('Lead_Time_Days',        'mean'),
        Avg_Response_Hrs   = ('Response_Hours',        'mean'),
        Avg_Issue_Res      = ('Issue_Resolution_Pct',  'mean'),
    ).round(2).reset_index()
    agg['Quality_Score']   = (100 - agg['Avg_Defect_Rate'] * 10).clip(0, 100)
    agg['Delivery_Score']  = agg['Avg_OTIF']
    agg['Cost_Score']      = ((2 - agg['Avg_Price_Index']) * 100).clip(0, 100)
    agg['Service_Score']   = agg['Avg_Issue_Res']
    agg['Composite_Score'] = (
        agg['Quality_Score']  * 0.30 +
        agg['Delivery_Score'] * 0.35 +
        agg['Cost_Score']     * 0.20 +
        agg['Service_Score']  * 0.15
    ).round(1)
    sup_agg = agg.sort_values('Composite_Score', ascending=False).reset_index(drop=True)

def _demo_data():
    global inv_df, dem_df, sup_df, log_df, sup_agg
    np.random.seed(42)
    inv_df = pd.DataFrame({
        'Product':       ['Lipstick A','Foundation B','Bread D','Vitamins F','Sunscreen H','Granola J'],
        'Category':      ['Beauty','Beauty','Food','Health','Beauty','Food'],
        'Unit_Cost':     [45, 80, 5, 30, 55, 12],
        'Stock_Level':   [300, 60, 100, 250, 180, 400],
        'Reorder_Point': [200,150, 500, 300, 250, 350],
        'Safety_Stock':  [100, 80, 200, 120, 100, 130],
        'Avg_Daily_Sales':[15, 10, 30, 20, 14, 22],
        'Inventory_Value':[13500,4800,500,7500,9900,4800],
        'DIO_Days':      [20, 6, 3.3, 12.5, 12.9, 18.2],
        'Stockout_Flag': [0, 1, 1, 0, 0, 0],
        'Slow_Mover_Flag':[0, 0, 0, 0, 0, 0],
        'Shelf_Life_Days':[180,365,3,730,365,60],
        'Expiry_Date':   ['2024-07-01','2025-01-01','2024-01-04','2025-12-31','2025-01-01','2024-03-01'],
        'Days_To_Expiry':[180,365,3,730,365,60],
        'Expiry_Alert':  [1,0,1,0,0,1],
    })
    dates = pd.date_range('2024-01-01', periods=30)
    rows = []
    for p, c, uc in [('Lipstick A','Beauty',45),('Foundation B','Beauty',80),
                      ('Bread D','Food',5),('Vitamins F','Health',30)]:
        for d in dates:
            f = np.random.randint(20,80)
            a = int(f * np.random.uniform(0.7, 1.3))
            rows.append({'Date':d,'Product':p,'Category':c,'Forecast':f,
                         'Actual_Sales':a,'Forecast_Error':abs(a-f),
                         'Forecast_Accuracy':round(max(0,1-abs(a-f)/max(f,1))*100,1),
                         'Promo_Flag':1 if d.weekday()==6 else 0,'Unit_Cost':uc})
    dem_df = pd.DataFrame(rows)
    dem_df['Date'] = pd.to_datetime(dem_df['Date'])

    sup_rows = []
    for sup in ['SupplierAlpha','SupplierBeta','SupplierGamma','SupplierDelta']:
        for m in range(6):
            mo = (datetime(2024,1,1) + timedelta(days=30*m)).strftime('%Y-%m')
            to = np.random.randint(40,120)
            ot = int(to*np.random.uniform(0.75,1.0))
            co = int(to*np.random.uniform(0.8,1.0))
            sup_rows.append({'Month':mo,'Supplier':sup,'Total_Orders':to,
                'On_Time_Orders':ot,'Complete_Orders':co,
                'OTIF_Rate':round(min(ot,co)/to*100,1),
                'Defect_Rate_Pct':round(np.random.uniform(0.5,4),2),
                'Return_Rate_Pct':round(np.random.uniform(0.3,3),2),
                'Complaint_Rate_Pct':round(np.random.uniform(0.2,2),2),
                'Transit_Damage_Pct':round(np.random.uniform(0.1,2),2),
                'Price_Index':round(np.random.uniform(0.87,1.13),3),
                'Lead_Time_Days':np.random.randint(3,21),
                'Response_Hours':np.random.randint(1,48),
                'Issue_Resolution_Pct':round(np.random.uniform(70,100),1)})
    sup_df = pd.DataFrame(sup_rows)

    log_rows = []
    for m in range(6):
        mo = (datetime(2024,1,1)+timedelta(days=30*m)).strftime('%Y-%m')
        for region in ['North','South','East','West']:
            rev = np.random.randint(50000,200000)
            lc  = int(rev*np.random.uniform(0.05,0.15))
            log_rows.append({'Month':mo,'Region':region,'Total_Revenue':rev,
                             'Logistics_Cost':lc,'Logistics_Pct':round(lc/rev*100,2)})
    log_df = pd.DataFrame(log_rows)
    _build_supplier_scores()


# ── Utility helpers ──────────────────────────────────────────────────────────

def _months_back(q: str) -> int:
    """Extract number of months from phrases like 'last 6 months' / 'recent 3 months'."""
    m = re.search(r'(\d+)\s*month', q)
    if m:
        return int(m.group(1))
    if 'last year' in q or 'past year' in q:
        return 12
    if 'last quarter' in q or 'past quarter' in q:
        return 3
    return 6  # default

def _recent_months_filter(df, col='Date', n=6):
    cutoff = df[col].max() - pd.DateOffset(months=n)
    return df[df[col] >= cutoff]

def _fmt_table(df, max_rows=15) -> str:
    """Return a compact pipe-delimited text table for embedding in answers."""
    subset = df.head(max_rows)
    header = ' | '.join(str(c) for c in subset.columns)
    sep    = '-+-'.join('-'*min(len(str(c)),18) for c in subset.columns)
    rows   = []
    for _, r in subset.iterrows():
        cells = []
        for v in r:
            if isinstance(v, float): cells.append(f"{v:,.2f}")
            else: cells.append(str(v))
        rows.append(' | '.join(cells))
    return '\n'.join([header, sep] + rows)

def _bullet(items) -> str:
    return '\n'.join(f"  • {i}" for i in items)


# ── Core analytical engine ───────────────────────────────────────────────────

def analyse(q: str) -> dict:
    """
    Parse a free-form question and return {answer, type, data?, chart_hint?}.
    Supports compound phrases, time ranges, grouping dimensions, report generation.
    """
    try:
        # ── SUMMARY / REPORT requests ────────────────────────────────────────
        if any(w in q for w in ['summary', 'report', 'overview', 'analysis', 'analyse', 'analyze']):
            return _generate_report(q)

        # ── EXPIRY ───────────────────────────────────────────────────────────
        if 'expir' in q or 'shelf life' in q:
            return _expiry_analysis(q)

        # ── INVENTORY ────────────────────────────────────────────────────────
        if any(w in q for w in ['inventory value', 'total inventory', 'stock value', 'inventory total']):
            return _inventory_value(q)
        if any(w in q for w in ['dio', 'days of inventory', 'turnover days', 'inventory days']):
            return _dio_analysis(q)
        if any(w in q for w in ['stockout', 'out of stock', 'below safety', 'safety stock alert']):
            return _stockout_analysis(q)
        if any(w in q for w in ['slow mover', 'slow-mover', 'slow moving', 'not selling']):
            return _slow_movers(q)
        if any(w in q for w in ['inventory breakdown', 'inventory by category', 'category inventory',
                                  'by category', 'per category']) and 'inventory' in q:
            return _inventory_by_category(q)
        if 'logistics' in q or 'shipping cost' in q or 'transport cost' in q:
            return _logistics_analysis(q)
        if 'inventory' in q:
            return _inventory_overview(q)

        # ── DEMAND / SALES ────────────────────────────────────────────────────
        if any(w in q for w in ['forecast accuracy', 'prediction accuracy', 'mape', 'forecast error']):
            return _forecast_accuracy(q)
        if any(w in q for w in ['demand volatility', 'volatility', 'coefficient of variation', 'cv ',
                                  'demand variation']):
            return _demand_volatility(q)
        if any(w in q for w in ['promo lift', 'promotion impact', 'promo effect', 'promotion sales']):
            return _promo_lift(q)
        if any(w in q for w in ['safety stock', 'reorder recommendation', 'replenishment plan',
                                  'recommended stock', 'suggest order']):
            return _safety_stock(q)
        if any(w in q for w in ['reorder', 'restocking', 'need to order', 'low stock alert']):
            return _reorder_needed(q)
        if any(w in q for w in ['sales by product', 'product sales', 'top product', 'best product',
                                  'worst product', 'lowest product', 'sales breakdown']):
            return _product_sales_analysis(q)
        if any(w in q for w in ['sales by category', 'category sales', 'by product category']):
            return _category_sales(q)
        if 'sales trend' in q or 'sales over time' in q or 'monthly sales' in q:
            return _sales_trend(q)
        if any(w in q for w in ['total sales', 'overall sales', 'how much sold',
                                  'total units', 'units sold']):
            return _total_sales(q)
        if any(w in q for w in ['today', "today's"]):
            return _sales_period(q, 'today')
        if any(w in q for w in ['yesterday', "yesterday's"]):
            return _sales_period(q, 'yesterday')
        if 'january' in q or 'jan ' in q:
            return _sales_period(q, 'january')

        # ── SUPPLIER ─────────────────────────────────────────────────────────
        if any(w in q for w in ['best supplier', 'top supplier', 'highest scoring supplier']):
            return _supplier_best_worst(q, 'best')
        if any(w in q for w in ['worst supplier', 'lowest supplier', 'poor supplier', 'underperforming supplier']):
            return _supplier_best_worst(q, 'worst')
        if any(w in q for w in ['supplier ranking', 'supplier score', 'composite score', 'all suppliers']):
            return _supplier_scores(q)
        if any(w in q for w in ['otif', 'on time in full', 'on-time delivery', 'delivery rate']):
            return _supplier_otif(q)
        if any(w in q for w in ['defect rate', 'defect', 'quality rate', 'batch quality',
                                  'complaint rate', 'return rate']):
            return _supplier_quality(q)
        if any(w in q for w in ['lead time', 'delivery time', 'order to delivery']):
            return _supplier_lead_time(q)
        if any(w in q for w in ['response time', 'response hours', 'issue resolution',
                                  'service level', 'support']):
            return _supplier_service(q)
        if 'supplier' in q:
            return _supplier_overview(q)

        # ── FALLBACK – still generate something useful ────────────────────────
        return _smart_fallback(q)

    except Exception as e:
        return {
            "answer": f"⚠️ An error occurred while processing your question: {e}\n"
                       "Please rephrase or try a more specific question.",
            "type": "error"
        }


# ── Report generators ────────────────────────────────────────────────────────

def _generate_report(q: str) -> dict:
    n = _months_back(q)
    lines = [f"📊  SUPPLY CHAIN SUMMARY REPORT  (last {n} months)\n{'='*55}"]

    # -- Inventory
    total_inv = inv_df['Inventory_Value'].sum()
    stockouts = inv_df['Stockout_Flag'].sum()
    slow      = inv_df['Slow_Mover_Flag'].sum()
    expiry_al = inv_df['Expiry_Alert'].sum()
    avg_dio   = round(inv_df['DIO_Days'].mean(), 1)
    lines += [
        "\n📦  MODULE 1 – INVENTORY HEALTH",
        f"  Total Inventory Value : ${total_inv:,.2f}",
        f"  Average DIO           : {avg_dio} days",
        f"  Stockout SKUs         : {stockouts}",
        f"  Slow-Moving SKUs      : {slow}",
        f"  Expiry Alerts         : {expiry_al}",
    ]
    by_cat = inv_df.groupby('Category')['Inventory_Value'].sum().sort_values(ascending=False)
    lines.append("  By Category:")
    for cat, val in by_cat.items():
        lines.append(f"    {cat:12s} ${val:>12,.2f}")

    # -- Demand
    dem_recent = _recent_months_filter(dem_df, n=n)
    acc  = round(dem_recent['Forecast_Accuracy'].mean(), 1)
    pa   = dem_recent[dem_recent['Promo_Flag']==1]['Actual_Sales'].mean()
    npa  = dem_recent[dem_recent['Promo_Flag']==0]['Actual_Sales'].mean()
    lift = round((pa-npa)/npa*100,1) if npa else 0
    top5 = dem_recent.groupby('Product')['Actual_Sales'].sum().sort_values(ascending=False).head(5)
    lines += [
        "\n📈  MODULE 2 – DEMAND FORECAST",
        f"  Forecast Accuracy     : {acc}%",
        f"  Promo Sales Lift      : {lift}%",
        f"  Top 5 Products (units):",
    ]
    for p, v in top5.items():
        lines.append(f"    {p:20s} {v:>8,} units")

    # -- Supplier
    best  = sup_agg.iloc[0]
    worst = sup_agg.iloc[-1]
    avg_otif = round(sup_agg['Avg_OTIF'].mean(), 1)
    avg_def  = round(sup_agg['Avg_Defect_Rate'].mean(), 2)
    lines += [
        "\n🤝  MODULE 3 – SUPPLIER PERFORMANCE",
        f"  Avg OTIF Rate         : {avg_otif}%",
        f"  Avg Defect Rate       : {avg_def}%",
        f"  Best Supplier         : {best['Supplier']} (score {best['Composite_Score']})",
        f"  Worst Supplier        : {worst['Supplier']} (score {worst['Composite_Score']})",
        "\n  Supplier Ranking:",
    ]
    for _, r in sup_agg.iterrows():
        lines.append(f"    {r['Supplier']:18s} score={r['Composite_Score']:5.1f}  OTIF={r['Avg_OTIF']:5.1f}%")

    table_data = sup_agg[['Supplier','Composite_Score','Avg_OTIF','Avg_Defect_Rate']].to_dict('records')
    return {"answer": '\n'.join(lines), "type": "table", "data": table_data}


def _expiry_analysis(q: str) -> dict:
    n = _months_back(q)
    need_by_cat = 'category' in q or 'by cat' in q or 'per cat' in q
    # Filter alerts
    alerts = inv_df[inv_df['Expiry_Alert'] == 1].copy()
    if alerts.empty:
        return {"answer": "✅ No expiry alerts found – all products have shelf life > 180 days.", "type": "text"}

    lines = [f"⚠️  EXPIRY DATE ANALYSIS  (shelf life < 180 days)\n{'='*50}"]
    lines.append(f"  Total SKUs at risk : {len(alerts)}")

    data = alerts[['Product','Category','Days_To_Expiry','Expiry_Date','Stock_Level']].copy()
    data = data.sort_values('Days_To_Expiry')

    # By category summary
    if need_by_cat or True:  # always show category breakdown
        by_cat = data.groupby('Category').agg(
            SKU_Count  = ('Product', 'count'),
            Avg_Days_To_Expiry = ('Days_To_Expiry', 'mean'),
            Total_Stock = ('Stock_Level', 'sum')
        ).round(1).reset_index()
        lines.append("\n  By Category:")
        for _, r in by_cat.iterrows():
            lines.append(f"    {r['Category']:12s}  SKUs={r['SKU_Count']}  "
                         f"Avg days to expiry={r['Avg_Days_To_Expiry']}  "
                         f"Total stock={r['Total_Stock']}")

    lines.append("\n  Detailed Product List:")
    for _, r in data.iterrows():
        urgency = "🔴 URGENT" if r['Days_To_Expiry'] < 30 else ("🟡 WARN" if r['Days_To_Expiry'] < 90 else "🟢")
        lines.append(f"    {urgency}  {r['Product']} [{r['Category']}]  "
                     f"expires {r['Expiry_Date']}  ({r['Days_To_Expiry']} days)  "
                     f"stock={r['Stock_Level']}")

    lines.append(f"\n  Recommendation: Prioritize markdown/promotion for products expiring within 30 days.")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": data.to_dict('records')}


def _inventory_value(q: str) -> dict:
    total  = float(inv_df['Inventory_Value'].sum())
    target = 500_000.0
    pct    = round(total/target*100, 1)
    by_cat = inv_df.groupby('Category').agg(
        Value=('Inventory_Value','sum'), SKUs=('Product','count')
    ).reset_index()
    by_cat['Share%'] = (by_cat['Value']/total*100).round(1)
    lines = [
        f"💰  INVENTORY VALUE ANALYSIS",
        f"  Total Value  : ${total:,.2f}",
        f"  Target       : ${target:,.2f}",
        f"  vs. Target   : {pct}%",
        f"\n  By Category:",
    ]
    for _, r in by_cat.sort_values('Value', ascending=False).iterrows():
        lines.append(f"    {r['Category']:12s}  ${r['Value']:>12,.2f}  ({r['Share%']}%  /  {r['SKUs']} SKUs)")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": by_cat.to_dict('records')}


def _dio_analysis(q: str) -> dict:
    overall = round(float(inv_df['DIO_Days'].mean()), 1)
    by_cat  = inv_df.groupby('Category')['DIO_Days'].agg(['mean','min','max']).round(1).reset_index()
    by_cat.columns = ['Category','Avg_DIO','Min_DIO','Max_DIO']
    detail  = inv_df[['Product','Category','DIO_Days','Stock_Level','Avg_Daily_Sales']].sort_values('DIO_Days', ascending=False)
    lines   = [
        f"⏱️  DAYS OF INVENTORY OUTSTANDING (DIO)",
        f"  Overall Avg DIO : {overall} days",
        f"\n  By Category       Avg    Min    Max",
        '  '+'-'*40,
    ]
    for _, r in by_cat.iterrows():
        lines.append(f"  {r['Category']:14s}   {r['Avg_DIO']:5.1f}  {r['Min_DIO']:5.1f}  {r['Max_DIO']:5.1f}")
    lines.append(f"\n  Highest DIO Products (potential overstock):")
    for _, r in detail.head(5).iterrows():
        lines.append(f"    {r['Product']:20s}  DIO={r['DIO_Days']:6.1f}d  stock={r['Stock_Level']}  "
                     f"avg_daily_sales={r['Avg_Daily_Sales']}")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": detail.to_dict('records')}


def _stockout_analysis(q: str) -> dict:
    below = inv_df[inv_df['Stockout_Flag'] == 1]
    if below.empty:
        return {"answer": "✅ No stockouts detected – all products are above safety stock levels.", "type": "text"}
    rate  = round(len(below)/len(inv_df)*100, 1)
    lines = [
        f"🚨  STOCKOUT / SAFETY STOCK ALERTS",
        f"  {len(below)} SKUs below safety stock  (stockout rate {rate}%)",
        f"\n  Affected Products:",
    ]
    for _, r in below.iterrows():
        gap = r['Safety_Stock'] - r['Stock_Level']
        lines.append(f"    {r['Product']:20s} [{r['Category']}]  "
                     f"stock={r['Stock_Level']}  safety={r['Safety_Stock']}  gap={gap}")
    lines.append(f"\n  Action: Initiate replenishment orders immediately for these SKUs.")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": below[['Product','Category','Stock_Level','Safety_Stock']].to_dict('records')}


def _slow_movers(q: str) -> dict:
    slow = inv_df[inv_df['Slow_Mover_Flag'] == 1]
    if slow.empty:
        # compute from DIO if flag all zero
        slow = inv_df[inv_df['DIO_Days'] > 60].copy()
    if slow.empty:
        return {"answer": "✅ No slow-moving products detected.", "type": "text"}
    lines = [f"🐢  SLOW-MOVING INVENTORY ANALYSIS",
             f"  {len(slow)} slow-moving SKUs (DIO > 60 days):"]
    for _, r in slow.sort_values('DIO_Days', ascending=False).iterrows():
        lines.append(f"    {r['Product']:20s}  DIO={r['DIO_Days']:6.1f}d  "
                     f"value=${r['Inventory_Value']:,.0f}")
    lines.append("\n  Recommendation: Consider promotions, markdowns, or clearance for these items.")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": slow[['Product','Category','DIO_Days','Inventory_Value']].to_dict('records')}


def _inventory_by_category(q: str) -> dict:
    grp = inv_df.groupby('Category').agg(
        Total_Value   = ('Inventory_Value','sum'),
        SKU_Count     = ('Product','count'),
        Avg_DIO       = ('DIO_Days','mean'),
        Stockout_SKUs = ('Stockout_Flag','sum'),
        Expiry_Alerts = ('Expiry_Alert','sum'),
    ).round(2).reset_index()
    total = grp['Total_Value'].sum()
    grp['Value_Share%'] = (grp['Total_Value']/total*100).round(1)
    lines = [f"📂  INVENTORY BREAKDOWN BY CATEGORY"]
    for _, r in grp.sort_values('Total_Value', ascending=False).iterrows():
        lines.append(
            f"\n  [{r['Category']}]"
            f"\n    Value   : ${r['Total_Value']:,.2f}  ({r['Value_Share%']}% of total)"
            f"\n    SKUs    : {r['SKU_Count']}  |  Avg DIO = {r['Avg_DIO']} days"
            f"\n    Alerts  : {r['Stockout_SKUs']} stockouts  /  {r['Expiry_Alerts']} expiry alerts"
        )
    return {"answer": '\n'.join(lines), "type": "table",
            "data": grp.to_dict('records')}


def _inventory_overview(q: str) -> dict:
    t = inv_df['Inventory_Value'].sum()
    return {"answer":
        f"📦  INVENTORY OVERVIEW\n"
        f"  Total Value    : ${t:,.2f}\n"
        f"  Avg DIO        : {inv_df['DIO_Days'].mean():.1f} days\n"
        f"  Total SKUs     : {len(inv_df)}\n"
        f"  Stockout SKUs  : {inv_df['Stockout_Flag'].sum()}\n"
        f"  Expiry Alerts  : {inv_df['Expiry_Alert'].sum()}\n"
        f"  Slow Movers    : {inv_df['Slow_Mover_Flag'].sum()}\n"
        f"\n  💡 Ask more specific questions like:\n"
        f"     'expiry summary by category'\n"
        f"     'inventory breakdown by category'\n"
        f"     'which products need reordering?'",
        "type": "text"}


def _logistics_analysis(q: str) -> dict:
    n = _months_back(q)
    rev = float(log_df['Total_Revenue'].sum())
    lc  = float(log_df['Logistics_Cost'].sum())
    pct = round(lc/rev*100, 2)
    by_reg = log_df.groupby('Region').agg(
        Revenue=('Total_Revenue','sum'), Logistics=('Logistics_Cost','sum')
    ).reset_index()
    by_reg['Pct'] = (by_reg['Logistics']/by_reg['Revenue']*100).round(2)
    by_mon = log_df.groupby('Month').agg(
        Revenue=('Total_Revenue','sum'), Logistics=('Logistics_Cost','sum')
    ).reset_index()
    by_mon['Pct'] = (by_mon['Logistics']/by_mon['Revenue']*100).round(2)
    lines = [
        f"🚚  LOGISTICS COST ANALYSIS",
        f"  Total Revenue   : ${rev:,.2f}",
        f"  Logistics Cost  : ${lc:,.2f}  ({pct}% of revenue)",
        f"\n  By Region:",
    ]
    for _, r in by_reg.sort_values('Pct', ascending=False).iterrows():
        lines.append(f"    {r['Region']:8s}  {r['Pct']:5.2f}%  (${r['Logistics']:,.2f} / ${r['Revenue']:,.2f})")
    lines.append(f"\n  Monthly Trend:")
    for _, r in by_mon.iterrows():
        lines.append(f"    {r['Month']}  {r['Pct']:5.2f}%")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": by_reg.to_dict('records')}


def _forecast_accuracy(q: str) -> dict:
    n = _months_back(q)
    sub = _recent_months_filter(dem_df, n=n)
    overall = round(sub['Forecast_Accuracy'].mean(), 1)
    by_prod = sub.groupby('Product')['Forecast_Accuracy'].agg(['mean','min','max']).round(1).reset_index()
    by_prod.columns = ['Product','Avg%','Min%','Max%']
    lines = [
        f"🎯  FORECAST ACCURACY ANALYSIS  (last {n} months)",
        f"  Overall Avg Accuracy : {overall}%",
        f"\n  By Product:",
    ]
    for _, r in by_prod.sort_values('Avg%').iterrows():
        flag = "⚠️" if r['Avg%'] < 75 else ("✅" if r['Avg%'] >= 90 else "")
        lines.append(f"    {flag} {r['Product']:20s}  avg={r['Avg%']}%  min={r['Min%']}%  max={r['Max%']}%")
    lines.append(f"\n  ⚠️  Products with accuracy < 75% may need forecast model review.")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": by_prod.to_dict('records')}


def _demand_volatility(q: str) -> dict:
    n = _months_back(q)
    sub = _recent_months_filter(dem_df, n=n)
    rows = []
    for prod, g in sub.groupby('Product'):
        mean = g['Actual_Sales'].mean()
        cv   = round(g['Actual_Sales'].std()/mean*100, 1) if mean else 0
        risk = "HIGH" if cv > 40 else ("MEDIUM" if cv > 20 else "LOW")
        rows.append({"Product": prod, "Avg_Sales": round(mean, 1), "CV%": cv, "Risk": risk})
    rows.sort(key=lambda x: x['CV%'], reverse=True)
    lines = [
        f"📉  DEMAND VOLATILITY  (last {n} months)",
        f"  (Coefficient of Variation = Std/Mean × 100)",
        f"\n  Product                 Avg Sales   CV%   Risk",
        '  '+'-'*52,
    ]
    for r in rows:
        emoji = "🔴" if r['Risk']=="HIGH" else ("🟡" if r['Risk']=="MEDIUM" else "🟢")
        lines.append(f"  {emoji} {r['Product']:20s}  {r['Avg_Sales']:>8.1f}   {r['CV%']:5.1f}  {r['Risk']}")
    return {"answer": '\n'.join(lines), "type": "table", "data": rows}


def _promo_lift(q: str) -> dict:
    n = _months_back(q)
    sub = _recent_months_filter(dem_df, n=n)
    pa  = sub[sub['Promo_Flag']==1]['Actual_Sales'].mean()
    npa = sub[sub['Promo_Flag']==0]['Actual_Sales'].mean()
    lift = round((pa-npa)/npa*100, 1) if npa else 0
    by_prod = sub.groupby('Product').apply(
        lambda g: pd.Series({
            'Promo_Avg':   g[g['Promo_Flag']==1]['Actual_Sales'].mean() if (g['Promo_Flag']==1).any() else 0,
            'Normal_Avg':  g[g['Promo_Flag']==0]['Actual_Sales'].mean() if (g['Promo_Flag']==0).any() else 0,
        })
    ).reset_index()
    by_prod['Lift%'] = ((by_prod['Promo_Avg']-by_prod['Normal_Avg'])/by_prod['Normal_Avg']*100).round(1).fillna(0)
    lines = [
        f"🎁  PROMOTION IMPACT ANALYSIS  (last {n} months)",
        f"  Overall Promo Lift : {lift}%",
        f"  Avg sales on promo days   : {pa:.1f} units",
        f"  Avg sales on normal days  : {npa:.1f} units",
        f"\n  By Product:",
    ]
    for _, r in by_prod.sort_values('Lift%', ascending=False).iterrows():
        lines.append(f"    {r['Product']:20s}  promo={r['Promo_Avg']:.1f}  "
                     f"normal={r['Normal_Avg']:.1f}  lift={r['Lift%']}%")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": by_prod.to_dict('records')}


def _safety_stock(q: str) -> dict:
    Z, lt = 1.65, 7
    rows = []
    for prod, g in dem_df.groupby('Product'):
        sigma  = g['Actual_Sales'].std()
        rec_ss = round(Z * sigma * (lt ** 0.5))
        inv_r  = inv_df[inv_df['Product']==prod]
        if inv_r.empty: continue
        cur = int(inv_r.iloc[0]['Stock_Level'])
        rows.append({"Product": prod,
                     "Cur_Stock": cur,
                     "Rec_Safety_Stock": rec_ss,
                     "Gap": cur - rec_ss,
                     "Status": "✅ OK" if cur >= rec_ss else "⚠️ REORDER"})
    rows.sort(key=lambda x: x['Gap'])
    lines = [
        f"📋  SAFETY STOCK RECOMMENDATIONS",
        f"  Formula: Z × σ × √(lead_time)  |  Z={Z} (95% SL)  lead_time={lt} days",
        f"\n  Product               Cur_Stock  Rec_Safety   Gap   Status",
        '  '+'-'*60,
    ]
    for r in rows:
        lines.append(f"  {r['Product']:20s}  {r['Cur_Stock']:>9}  {r['Rec_Safety_Stock']:>10}  "
                     f"{r['Gap']:>5}  {r['Status']}")
    need = [r['Product'] for r in rows if r['Gap'] < 0]
    if need:
        lines.append(f"\n  🚨 Immediate Reorder Required: {', '.join(need)}")
    return {"answer": '\n'.join(lines), "type": "table", "data": rows}


def _reorder_needed(q: str) -> dict:
    Z, lt = 1.65, 7
    reorder = []
    for prod, g in dem_df.groupby('Product'):
        sigma  = g['Actual_Sales'].std()
        rec_ss = round(Z * sigma * (lt ** 0.5))
        inv_r  = inv_df[inv_df['Product']==prod]
        if inv_r.empty: continue
        cur = int(inv_r.iloc[0]['Stock_Level'])
        if cur < rec_ss:
            qty = rec_ss - cur + int(g['Actual_Sales'].mean() * lt)
            reorder.append({"Product": prod, "Stock_Level": cur,
                             "Rec_Safety": rec_ss, "Suggested_Order_Qty": qty})
    if not reorder:
        return {"answer": "✅ All products have sufficient stock – no reordering needed.", "type": "text"}
    lines = [f"🛒  REORDER RECOMMENDATIONS  ({len(reorder)} products)",
             f"\n  Product               Stock  Safety  Suggested_Order",
             '  '+'-'*52]
    for r in reorder:
        lines.append(f"  {r['Product']:20s}  {r['Stock_Level']:>5}  {r['Rec_Safety']:>6}  "
                     f"{r['Suggested_Order_Qty']:>16}")
    return {"answer": '\n'.join(lines), "type": "table", "data": reorder}


def _product_sales_analysis(q: str) -> dict:
    n    = _months_back(q)
    sub  = _recent_months_filter(dem_df, n=n)
    grp  = sub.groupby('Product')['Actual_Sales'].sum().sort_values(ascending=False).reset_index()
    total= grp['Actual_Sales'].sum()
    grp['Share%'] = (grp['Actual_Sales']/total*100).round(1)
    lines = [
        f"📦  PRODUCT SALES ANALYSIS  (last {n} months)",
        f"  Total Units Sold : {total:,}",
        f"\n  Rank  Product                Units   Share%",
        '  '+'-'*52,
    ]
    for i, (_, r) in enumerate(grp.iterrows(), 1):
        lines.append(f"  #{i:<4d} {r['Product']:22s} {r['Actual_Sales']:>6,}   {r['Share%']}%")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": grp.to_dict('records')}


def _category_sales(q: str) -> dict:
    n   = _months_back(q)
    sub = _recent_months_filter(dem_df, n=n)
    grp = sub.groupby('Category')['Actual_Sales'].sum().sort_values(ascending=False).reset_index()
    total = grp['Actual_Sales'].sum()
    grp['Share%'] = (grp['Actual_Sales']/total*100).round(1)
    lines = [f"📊  SALES BY CATEGORY  (last {n} months)", f"  Total Units : {total:,}", ""]
    for _, r in grp.iterrows():
        bar = '█' * int(r['Share%']/2)
        lines.append(f"  {r['Category']:12s}  {r['Actual_Sales']:>7,}  {r['Share%']:5.1f}%  {bar}")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": grp.to_dict('records')}


def _sales_trend(q: str) -> dict:
    n   = _months_back(q)
    sub = _recent_months_filter(dem_df, n=n)
    sub = sub.copy()
    sub['Month'] = sub['Date'].dt.to_period('M').astype(str)
    trend = sub.groupby('Month')['Actual_Sales'].sum().reset_index()
    lines = [f"📈  MONTHLY SALES TREND  (last {n} months)"]
    for _, r in trend.iterrows():
        bar = '▓' * int(r['Actual_Sales']/trend['Actual_Sales'].max()*30)
        lines.append(f"  {r['Month']}  {r['Actual_Sales']:>6,}  {bar}")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": trend.to_dict('records')}


def _total_sales(q: str) -> dict:
    n    = _months_back(q)
    sub  = _recent_months_filter(dem_df, n=n)
    tot  = int(sub['Actual_Sales'].sum())
    avg  = round(sub['Actual_Sales'].mean(), 1)
    fa   = round(sub['Forecast_Accuracy'].mean(), 1)
    return {"answer":
        f"💹  TOTAL SALES SUMMARY  (last {n} months)\n"
        f"  Units Sold           : {tot:,}\n"
        f"  Avg Daily Sales      : {avg}\n"
        f"  Forecast Accuracy    : {fa}%",
        "type": "text"}


def _sales_period(q: str, period: str) -> dict:
    if period == 'today':
        d = dem_df['Date'].max()
        label = f"Today ({d.strftime('%Y-%m-%d')})"
    elif period == 'yesterday':
        d = dem_df['Date'].max() - timedelta(days=1)
        label = f"Yesterday ({d.strftime('%Y-%m-%d')})"
    elif period == 'january':
        sub = dem_df[dem_df['Date'].dt.month == 1]
        tot = int(sub['Actual_Sales'].sum())
        return {"answer": f"📅  January Sales: {tot:,} units total", "type": "text"}
    else:
        d = dem_df['Date'].max()
        label = d.strftime('%Y-%m-%d')

    sub = dem_df[dem_df['Date'] == d]
    if sub.empty:
        return {"answer": f"No data found for {label}.", "type": "text"}
    tot = int(sub['Actual_Sales'].sum())
    data = sub[['Product','Category','Actual_Sales','Forecast']].to_dict('records')
    lines = [f"📅  SALES FOR {label.upper()}", f"  Total Units : {tot:,}", ""]
    for r in data:
        lines.append(f"  {r['Product']:20s}  actual={r['Actual_Sales']}  forecast={r['Forecast']}")
    return {"answer": '\n'.join(lines), "type": "table", "data": data}


def _supplier_best_worst(q: str, mode: str) -> dict:
    r = sup_agg.iloc[0] if mode == 'best' else sup_agg.iloc[-1]
    tag = "🏆 BEST" if mode == 'best' else "⚠️ WORST"
    text = (
        f"{tag} SUPPLIER: {r['Supplier']}\n"
        f"  Composite Score  : {r['Composite_Score']}\n"
        f"  OTIF Rate        : {r['Avg_OTIF']:.1f}%\n"
        f"  Defect Rate      : {r['Avg_Defect_Rate']:.2f}%\n"
        f"  Lead Time        : {r['Avg_Lead_Time']:.1f} days\n"
        f"  Price Index      : {r['Avg_Price_Index']:.3f}\n"
        f"  Issue Resolution : {r['Avg_Issue_Res']:.1f}%"
    )
    return {"answer": text, "type": "text"}


def _supplier_scores(q: str) -> dict:
    lines = [
        f"🤝  SUPPLIER COMPOSITE SCORES",
        f"  Weights: Quality 30% | Delivery 35% | Cost 20% | Service 15%",
        f"\n  {'Supplier':18s} Score  OTIF%  Defect%  Lead(d)  Service%",
        '  '+'-'*65,
    ]
    for _, r in sup_agg.iterrows():
        lines.append(f"  {r['Supplier']:18s} {r['Composite_Score']:5.1f}  "
                     f"{r['Avg_OTIF']:5.1f}  {r['Avg_Defect_Rate']:7.2f}  "
                     f"{r['Avg_Lead_Time']:7.1f}  {r['Avg_Issue_Res']:8.1f}")
    cols = ['Supplier','Composite_Score','Quality_Score','Delivery_Score','Cost_Score','Service_Score']
    return {"answer": '\n'.join(lines), "type": "table",
            "data": sup_agg[cols].to_dict('records')}


def _supplier_otif(q: str) -> dict:
    n = _months_back(q)
    data = sup_agg[['Supplier','Avg_OTIF','Delivery_Score']].copy()
    lines = [f"📦  SUPPLIER OTIF RATES  (On-Time In-Full)"]
    for _, r in data.sort_values('Avg_OTIF', ascending=False).iterrows():
        bar = '█' * int(r['Avg_OTIF']/5)
        flag = "✅" if r['Avg_OTIF'] >= 95 else ("🟡" if r['Avg_OTIF'] >= 85 else "🔴")
        lines.append(f"  {flag} {r['Supplier']:18s}  {r['Avg_OTIF']:5.1f}%  {bar}")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": data.to_dict('records')}


def _supplier_quality(q: str) -> dict:
    cols = ['Supplier','Avg_Defect_Rate','Avg_Return_Rate','Avg_Complaint_Rate','Avg_Transit_Damage']
    data = sup_agg[cols].copy()
    lines = [f"🔍  SUPPLIER QUALITY METRICS"]
    for _, r in data.sort_values('Avg_Defect_Rate').iterrows():
        flag = "✅" if r['Avg_Defect_Rate'] < 1 else ("🟡" if r['Avg_Defect_Rate'] < 2 else "🔴")
        lines.append(f"  {flag} {r['Supplier']:18s}  "
                     f"defect={r['Avg_Defect_Rate']:.2f}%  "
                     f"return={r['Avg_Return_Rate']:.2f}%  "
                     f"complaint={r['Avg_Complaint_Rate']:.2f}%  "
                     f"transit_dmg={r['Avg_Transit_Damage']:.2f}%")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": data.to_dict('records')}


def _supplier_lead_time(q: str) -> dict:
    data = sup_agg[['Supplier','Avg_Lead_Time']].copy()
    lines = [f"⏰  SUPPLIER LEAD TIME ANALYSIS  (avg days)"]
    for _, r in data.sort_values('Avg_Lead_Time').iterrows():
        bar = '━' * int(r['Avg_Lead_Time'])
        flag = "✅" if r['Avg_Lead_Time'] <= 7 else ("🟡" if r['Avg_Lead_Time'] <= 14 else "🔴")
        lines.append(f"  {flag} {r['Supplier']:18s}  {r['Avg_Lead_Time']:5.1f}d  {bar}")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": data.to_dict('records')}


def _supplier_service(q: str) -> dict:
    data = sup_agg[['Supplier','Avg_Response_Hrs','Avg_Issue_Res']].copy()
    lines = [f"🛎️  SUPPLIER SERVICE METRICS"]
    for _, r in data.sort_values('Avg_Issue_Res', ascending=False).iterrows():
        flag = "✅" if r['Avg_Issue_Res'] >= 90 else ("🟡" if r['Avg_Issue_Res'] >= 80 else "🔴")
        lines.append(f"  {flag} {r['Supplier']:18s}  "
                     f"response={r['Avg_Response_Hrs']:.1f}h  "
                     f"issue_resolution={r['Avg_Issue_Res']:.1f}%")
    return {"answer": '\n'.join(lines), "type": "table",
            "data": data.to_dict('records')}


def _supplier_overview(q: str) -> dict:
    best  = sup_agg.iloc[0]
    worst = sup_agg.iloc[-1]
    avg_otif = round(sup_agg['Avg_OTIF'].mean(), 1)
    return {"answer":
        f"🤝  SUPPLIER OVERVIEW\n"
        f"  Suppliers Tracked : {len(sup_agg)}\n"
        f"  Avg OTIF Rate     : {avg_otif}%\n"
        f"  Best Supplier     : {best['Supplier']} (score {best['Composite_Score']})\n"
        f"  Worst Supplier    : {worst['Supplier']} (score {worst['Composite_Score']})\n"
        f"\n  💡 Try asking:\n"
        f"     'Show supplier composite scores'\n"
        f"     'Which supplier has the highest defect rate?'\n"
        f"     'Compare supplier lead times'",
        "type": "text"}


def _smart_fallback(q: str) -> dict:
    """Try to generate something useful even for unrecognised questions."""
    hints = []
    if any(w in q for w in ['how many', 'count', 'number of']):
        if 'sku' in q or 'product' in q:
            count = len(inv_df)
            hints.append(f"Total SKUs in inventory: {count}")
        if 'supplier' in q:
            hints.append(f"Total suppliers tracked: {len(sup_agg)}")
        if 'transaction' in q or 'order' in q:
            hints.append(f"Total demand records: {len(dem_df)}")

    if hints:
        return {"answer": '\n'.join(hints), "type": "text"}

    return {
        "answer": (
            "🤔  I couldn't identify a specific metric for that question.\n\n"
            "Here are some example questions I can answer:\n\n"
            "📦  Inventory\n"
            "  • 'Give me an inventory analysis summary'\n"
            "  • 'Summary of expiry dates by category for the last 6 months'\n"
            "  • 'Which products are below safety stock?'\n"
            "  • 'Show inventory breakdown by category'\n"
            "  • 'What is the logistics cost percentage?'\n\n"
            "📈  Demand & Sales\n"
            "  • 'Generate a supply chain report for the last 3 months'\n"
            "  • 'What is the forecast accuracy by product?'\n"
            "  • 'Show demand volatility analysis'\n"
            "  • 'What is the promo sales lift?'\n"
            "  • 'Which products need reordering?'\n\n"
            "🤝  Supplier\n"
            "  • 'Show supplier composite scores'\n"
            "  • 'Who is the best and worst supplier?'\n"
            "  • 'Compare supplier OTIF rates'\n"
            "  • 'Analyse supplier defect and return rates'"
        ),
        "type": "help"
    }


# ── Flask routes ──────────────────────────────────────────────────────────────

@app.route('/')
def home():
    return HTML_TEMPLATE

@app.route('/ask', methods=['POST'])
def ask():
    data     = request.get_json()
    question = data.get('question', '').strip()
    if not question:
        return jsonify({"answer": "Please enter a question.", "type": "text"}), 400
    result = analyse(question.lower())
    return jsonify(result)

@app.route('/health')
def health():
    return jsonify({"status": "ok", "data_loaded": inv_df is not None})


# ── HTML ──────────────────────────────────────────────────────────────────────

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Supply Chain AI Assistant</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Arial,sans-serif;background:#eef2f7;min-height:100vh;display:flex;flex-direction:column;align-items:center;padding:20px}
header{text-align:center;margin-bottom:16px}
header h1{color:#1a237e;font-size:1.7rem}
header p{color:#555;font-size:.9rem;margin-top:4px}
.shell{width:100%;max-width:940px;display:flex;gap:16px}
.side{width:230px;flex-shrink:0}
.card{background:#fff;border-radius:10px;padding:14px;box-shadow:0 2px 8px rgba(0,0,0,.08);margin-bottom:12px}
.card h3{color:#1a237e;font-size:.82rem;margin-bottom:8px;text-transform:uppercase;letter-spacing:.5px}
.card ul{list-style:none;padding:0}
.card li{font-size:.8rem;color:#444;padding:3px 0;cursor:pointer;border-radius:4px;padding:4px 6px}
.card li:hover{background:#e8eaf6;color:#1a237e}
.main{flex:1;display:flex;flex-direction:column}
.chat-box{flex:1;min-height:460px;max-height:560px;overflow-y:auto;background:#fafbfd;border:1px solid #dce4f0;border-radius:10px;padding:14px;margin-bottom:10px}
.msg{margin:8px 0;padding:10px 14px;border-radius:8px;max-width:88%;font-size:.9rem;line-height:1.55;word-wrap:break-word;white-space:pre-wrap}
.user{background:#1a237e;color:#fff;margin-left:auto}
.bot{background:#f0f4ff;color:#1a237e;border:1px solid #c5cae9}
.bot.error{background:#fff3f3;border-color:#ef9a9a;color:#b71c1c}
.input-row{display:flex;gap:8px}
.input-row input{flex:1;padding:11px 14px;border:1px solid #b0bec5;border-radius:8px;font-size:.95rem;color:#333}
.input-row input:focus{border-color:#1a237e;outline:none;box-shadow:0 0 0 2px rgba(26,35,126,.15)}
.input-row button{background:#1a237e;color:#fff;border:none;padding:11px 22px;border-radius:8px;cursor:pointer;font-size:.95rem;font-weight:600;transition:background .2s}
.input-row button:hover{background:#283593}
table{width:100%;border-collapse:collapse;margin-top:8px;font-size:.82rem}
th,td{border:1px solid #c5cae9;padding:5px 9px;text-align:left}
th{background:#e8eaf6;font-weight:600;color:#1a237e}
tr:nth-child(even){background:#f5f7ff}
</style>
</head>
<body>
<header>
  <h1>🔗 Supply Chain AI Assistant</h1>
  <p>Ask free-form questions — I'll analyse the data and generate a narrative answer</p>
</header>
<div class="shell">
  <div class="side">
    <div class="card">
      <h3>📦 Inventory</h3>
      <ul>
        <li onclick="ask('Give me an inventory analysis summary')">Inventory summary</li>
        <li onclick="ask('Expiry date summary by category last 6 months')">Expiry by category</li>
        <li onclick="ask('Inventory breakdown by category')">Breakdown by category</li>
        <li onclick="ask('Which products are below safety stock?')">Stockout alerts</li>
        <li onclick="ask('Show slow moving products')">Slow movers</li>
        <li onclick="ask('What is the logistics cost?')">Logistics cost %</li>
      </ul>
    </div>
    <div class="card">
      <h3>📈 Demand</h3>
      <ul>
        <li onclick="ask('Generate a full supply chain report last 3 months')">Full report (3M)</li>
        <li onclick="ask('Forecast accuracy analysis')">Forecast accuracy</li>
        <li onclick="ask('Demand volatility last 6 months')">Demand volatility</li>
        <li onclick="ask('Promotion sales lift analysis')">Promo lift</li>
        <li onclick="ask('Which products need reordering?')">Reorder list</li>
        <li onclick="ask('Monthly sales trend last 6 months')">Sales trend</li>
      </ul>
    </div>
    <div class="card">
      <h3>🤝 Supplier</h3>
      <ul>
        <li onclick="ask('Show supplier composite scores and ranking')">Supplier ranking</li>
        <li onclick="ask('Who is the best supplier?')">Best supplier</li>
        <li onclick="ask('Analyse supplier OTIF rates')">OTIF rates</li>
        <li onclick="ask('Supplier defect and quality analysis')">Quality metrics</li>
        <li onclick="ask('Compare supplier lead times')">Lead times</li>
        <li onclick="ask('Supplier service and response time analysis')">Service metrics</li>
      </ul>
    </div>
  </div>
  <div class="main">
    <div class="chat-box" id="chat"></div>
    <div class="input-row">
      <input id="qi" placeholder="Ask anything, e.g. 'summary of expiry by category last 6 months'…"
             onkeydown="if(event.key==='Enter')send()">
      <button onclick="send()">Send</button>
    </div>
  </div>
</div>
<script>
const box = document.getElementById('chat');
const qi  = document.getElementById('qi');

function greet(){
  addMsg("Hello! I'm your Supply Chain AI Assistant. I can answer free-form questions about inventory, demand forecasting, and supplier performance — just ask naturally!", 'bot');
}

function addMsg(html, cls){
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.innerHTML = html;
  box.appendChild(d);
  box.scrollTop = box.scrollHeight;
}

function ask(text){ 
  qi.value = text; 
  send(); 
}

function send(){
  const q = qi.value.trim();
  if(!q) return;
  addMsg(escHtml(q), 'user');
  qi.value = '';
  fetch('/ask', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({question: q})
  })
  .then(r => r.json())
  .then(showAnswer)
  .catch(() => addMsg('⚠️ Server error — please try again.', 'bot error'));
}

function showAnswer(d){
  const cls = d.type === 'error' ? 'bot error' : 'bot';
  let html = escHtml(d.answer);
  if(d.type === 'table' && d.data && d.data.length){
    html += buildTable(d.data);
  }
  addMsg(html, cls);
}

function buildTable(recs){
  if(!recs || !recs.length) return '';
  const hdrs = Object.keys(recs[0]);
  let t = '<table><thead><tr>' + hdrs.map(h => `<th>${h.replace(/_/g,' ')}</th>`).join('') + '</tr></thead><tbody>';
  recs.forEach(r => {
    t += '<tr>' + hdrs.map(h => {
      let v = r[h];
      if(typeof v === 'number') v = v.toLocaleString(undefined, {maximumFractionDigits: 2});
      return `<td>${v ?? ''}</td>`;
    }).join('') + '</tr>';
  });
  return t + '</tbody></table>';
}

function escHtml(s){
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;')
    .replace(/\\n/g, '<br>');
}

window.onload = greet;
</script>
</body>
</html>"""


if __name__ == '__main__':
    load_data()
    print("Starting Supply Chain AI Chatbot on http://localhost:5000")
    app.run(debug=True, port=5000)

