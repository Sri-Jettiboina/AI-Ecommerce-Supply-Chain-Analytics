# 🌍 AI-Powered Global E-Commerce Supply Chain Analytics

**Tools:** Python · R · Power BI · Tableau · Excel · Facebook Prophet · Scikit-learn · SAP Reference  
**Methodology:** Lean Six Sigma (DMAIC · FMEA · DPMO · SPC · Cpk)  
**Domain:** Global E-Commerce Supply Chain | 12 Products | 7 Regions | 12 Countries  
**Timeline:** 2 years of global order data (Jan 2023 – Dec 2024) | 3,000 transactions

---

## 🔗 Live Dashboards

[![Tableau Dashboard](https://img.shields.io/badge/Tableau-View%20Live%20Dashboard-E97627?style=for-the-badge&logo=tableau)](https://public.tableau.com/app/profile/uma.sridevi.jettiboina/viz/Ecommerce_Supply_Chain_Dashboard/Dashboard1?publish=yes)

[![Power BI Dashboard](https://img.shields.io/badge/Power%20BI-View%20Live%20Dashboard-F2C811?style=for-the-badge&logo=powerbi)](https://app.powerbi.com/groups/me/reports/f8353a91-fdc4-4c38-9b57-361494d0b175/f50519186c09887a0d59?experience=power-bi)

---

## 🔍 Business Problem

Global e-commerce supply chains face critical challenges in 2026 — late deliveries, supplier failures, customs delays and demand spikes during peak seasons like Black Friday. This project applies **AI + Lean Six Sigma** to solve three key problems:

- How can we use AI to forecast global demand 6 months ahead?
- Which suppliers and regions are underperforming and why?
- How do we detect supply chain anomalies before they become disruptions?

---

## 🎯 Project Objectives

- Build an **AI demand forecasting engine** using Facebook Prophet with seasonal detection
- Apply **Lean Six Sigma DMAIC** framework to identify and reduce supply chain defects
- Conduct **FMEA analysis** to score and prioritize supply chain risks
- Detect **anomalous transactions** using Isolation Forest machine learning
- Build interactive dashboards in **Power BI** and **Tableau Public**

---

## 📁 Project Structure

```
AI-Ecommerce-Supply-Chain-Analytics/
│
├── Project2_Ecommerce_Global_Supply_Chain.xlsx   # Master dataset (5 sheets)
├── Ecommerce_AI_Analysis.py                       # Python AI analysis script
├── chart1_eda_overview.png                        # EDA overview
├── chart2_six_sigma_spc.png                       # SPC control chart
├── chart3_prophet_forecast.png                    # AI demand forecast
├── chart4_anomaly_detection.png                   # Isolation Forest
├── chart5_supplier_risk_fmea.png                  # Supplier risk + FMEA
├── chart6_regional_performance.png                # Regional KPIs
└── README.md
```

---

## 📊 Dataset Overview

| Sheet | Rows | Description |
|---|---|---|
| Global_Orders | 3,000 | SAP-style global purchase orders across 12 countries |
| Six_Sigma_DMAIC | 17 | Full DMAIC framework with metrics and actions |
| FMEA_Risk | 10 | Failure modes with Severity, Occurrence, Detection scores |
| Supplier_Scorecard | 6 | Weighted KPI scorecard for all suppliers |
| Regional_KPIs | 7 | Performance metrics by global region |

**12 Products:** Smartphone Pro X, Wireless Earbuds, 4K Smart TV, Running Shoes, Yoga Mat, Coffee Maker, Vitamin C, Gaming Chair, Organic Face Cream, Kids Building Blocks, Laptop Backpack, Smart Watch

**7 Regions:** North America · Europe · APAC · Middle East · Latin America · Africa · South Asia

---

## ⚙️ Lean Six Sigma — DMAIC Framework

| Phase | Key Actions | Result |
|---|---|---|
| **Define** | Identified CTQs — OTD ≥ 95%, Return Rate ≤ 2% | DMAIC charter approved |
| **Measure** | Calculated DPMO, Sigma Level, Cpk baseline | 3.0σ current, target 4.0σ |
| **Analyze** | Fishbone + Pareto — Brazil customs = 42% of delays | Root causes identified |
| **Improve** | Prophet AI forecasting, safety stock model, carrier optimization | OTD improving |
| **Control** | SPC control charts, CAPA tracker, updated SOPs | Weekly monitoring active |

**Six Sigma Metrics:**
- DPMO: 64,354 (target: < 6,210 for 4σ)
- Current Sigma Level: 3.0σ (target: 4.0σ)
- On-Time Delivery: 93.5% (target: 95%)
- Return Rate: 3.8% (target: ≤ 2%)

---

## 🤖 AI Models Used

### Facebook Prophet — Demand Forecasting
- Trained on 24 months of global order data
- Detected Black Friday/Christmas seasonal peaks automatically
- Generated 6-month forward forecast with 95% confidence intervals
- Added `is_peak` regressor for Q4 holiday season

### Isolation Forest — Anomaly Detection
- Detected 180 anomalous transactions (6% of dataset)
- Features: Units Ordered, Lead Time, Lead Time Variance, Unit Price, Shipping Cost
- North America had highest anomaly concentration (68 anomalies)
- Electronics category showed most anomalies

---

## 📈 Key Insights

| Metric | Value | Insight |
|---|---|---|
| Total Revenue | $5.9M | Strong global demand across all regions |
| On-Time Delivery | 93.5% | Below 95% target — improvement needed |
| Return Rate | 3.8% | Above 2% target — product content issue |
| Top Region | APAC | Highest order volume (1,006 orders) |
| Worst Region | Latin America | Lowest OTD and highest returns (5.4%) |
| Peak Months | Nov-Dec | Black Friday/Christmas — 7x seasonal multiplier |
| High Risk Supplier | Pacific Traders | Lowest weighted score (88.6) — CAPA required |
| Top FMEA Risk | Single-source dependency | RPN = 240 — immediate action needed |
| Anomaly Rate | 6% | 180 anomalous transactions detected by AI |

---

## 📉 Dashboard Visuals

### Power BI Dashboard
| Visual | Tool | Description |
|---|---|---|
| KPI Cards | Power BI | Total Revenue, Orders, OTD% |
| Demand Trend | Python (matplotlib) | Actual demand line chart |
| Regional OTD | R (ggplot2) | On-time delivery by region |
| Revenue by Region | Power BI | Bar chart |
| Delivery Status | Power BI | Donut chart |
| FMEA RPN | Power BI | Risk Priority Numbers |
| Top Products | Power BI | Revenue by product |
| Slicers | Power BI | Year and Region filters |

### Tableau Dashboard
| View | Description |
|---|---|
| Revenue by Region | Horizontal bar chart |
| Delivery Status | Pie chart with percentages |
| Top Products | Revenue ranking |
| Supplier Performance | Delivery status breakdown |
| Regional Lead Time | Avg lead time comparison |

---

## 🛠️ Tools & Technologies

| Tool | Usage |
|---|---|
| Python (Prophet, sklearn) | AI forecasting + anomaly detection |
| Facebook Prophet | Time series demand forecasting |
| Isolation Forest | ML-based anomaly detection |
| R (ggplot2) | Statistical visualization in Power BI |
| Power BI | Interactive BI dashboard |
| Tableau Public | Supply chain analytics dashboard |
| Excel (DMAIC, FMEA) | Six Sigma framework and risk analysis |
| pandas, numpy | Data manipulation |
| matplotlib, seaborn | Statistical charts |
| SAP ERP Reference | Data structure and field naming |
| Lean Six Sigma | DMAIC, FMEA, DPMO, SPC, Cpk |

---

## 💡 Business Recommendations

1. **Fix Latin America customs delays** — 18 day lead time vs 12 day target — implement pre-clearance
2. **Pre-book Q4 carrier capacity** — Prophet detected 7x seasonal peak in Nov-Dec — book by October
3. **Qualify backup suppliers** — Single-source dependency is #1 FMEA risk (RPN=240)
4. **Reduce return rate** — Improve product descriptions to cut 3.8% returns to ≤ 2%
5. **Achieve 4σ process level** — Current 3σ means 64K DPMO — target 6K through improvements
6. **Implement AI demand sensing** — Prophet forecast + safety stock model prevents Q4 stockouts

---

## 🚀 How to Run the Python Analysis

```bash
# Step 1: Install required libraries
pip install prophet scikit-learn pandas numpy matplotlib seaborn openpyxl

# Step 2: Place both files in the same folder
# - Project2_Ecommerce_Global_Supply_Chain.xlsx
# - Ecommerce_AI_Analysis.py

# Step 3: Run the script
python Ecommerce_AI_Analysis.py

# Step 4: 6 charts will be generated automatically
```

---

## 👩‍💼 About

**Uma Sridevi Jettiboina**  
Supply Chain Analytics Manager | Cigna Health  
Jersey City, NJ | Open to Relocation  

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0077B5?style=flat&logo=linkedin)](https://www.linkedin.com/in/sri-devi-9301401a4/)
[![Email](https://img.shields.io/badge/Email-srijettiboina06%40gmail.com-D14836?style=flat&logo=gmail)](mailto:srijettiboina06@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-Sri--Jettiboina-181717?style=flat&logo=github)](https://github.com/Sri-Jettiboina)
[![Tableau](https://img.shields.io/badge/Tableau-Public%20Profile-E97627?style=flat&logo=tableau)](https://public.tableau.com/app/profile/uma.sridevi.jettiboina)

---

*This project demonstrates end-to-end AI-powered supply chain analytics combining Lean Six Sigma methodology with machine learning — targeting roles in supply chain analytics, capacity planning and technical program management.*
