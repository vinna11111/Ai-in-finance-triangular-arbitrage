# Triangular Arbitrage on Top-10 FX | AI in Finance Assignment

This project implements a **triangular arbitrage detection system** for the top-10 most traded currencies.  
It uses **tick-level bid/ask data** to identify profitable 3-currency cycles, with **low-latency optimizations** and an AI classifier to prioritize executable opportunities.  
Developed as part of the *AI in Finance Assignment*.

---

## 📌 Project Overview
- **Objective**: Detect triangular arbitrage opportunities in real-time and simulate execution.  
- **Currency Universe**: USD, EUR, JPY, GBP, AUD, CAD, CHF, NZD, CNH, SEK.  
- **Core Features**:
  - Maintain a **streaming currency graph** and compute cross-rates.  
  - Identify **executable 3-currency cycles** after transaction costs and slippage.  
  - Apply **profiling-driven optimizations** to reduce detection latency.  
  - Integrate an **AI classifier** to prioritize high-quality opportunities.  
- **Deployment**: Back-tested and validated using synthetic tick data; pipeline designed for real-time simulation.

---
