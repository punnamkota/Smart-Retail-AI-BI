# 📊 SmartRetail AI: Simplified Project Overview

This document explains exactly how your project works, from the code to the AI.

---

## 1. The Technology Stack (The "Body")

Think of the project in three simple layers:

### A. The Frontend (What you see)
*   **Tech**: HTML5, Vanilla CSS, and JavaScript.
*   **Design**: We used **Glassmorphism** (see-through, blurred backgrounds) and **Premium Typography** to make it look like a high-end SaaS product.
*   **Purpose**: To provide a clean, "WhatsApp-like" chat experience for the shopkeeper.

### B. The Backend (The "Engine")
*   **Tech**: **Flask (Python)**.
*   **Purpose**: It handles the user login, manages the different shop accounts, and passes messages between the User and the AI.
*   **Storage**: 
    *   **SQLite**: A fast database to store user passwords and sales data.
    *   **CSV Files**: Every shop owner gets their own private file (e.g., `retail_data_shop_1.csv`) for easy backup.

---

## 2. What is Vanna AI? (The "Bridge")

This is the question your mentor will ask. **Vanna is the most critical part.**

*   **Problem**: Usually, an AI (like ChatGPT) can't see your private database. It can only talk.
*   **Vanna's Solution**: Vanna acts as a **"Bridge"** or a **"Translator."**
    *   When you say: *"I sold 2 Snickers."*
    *   **Vanna** analyzes that sentence and says: *"Aha! The user wants to run the `log_sale` tool."*
    *   **Vanna** then automatically fills in the details (Product: Snickers, Quantity: 2) and runs the Python code to update your database.
*   **Why use it?**: It ensures 100% accuracy. The AI doesn't "guess" your sales; Vanna forces it to use the official tools we built.

---

## 3. The GenAI Engine (The "Brain")

*   **Tech**: **Ollama** running **Llama 3.1 (8-Billion Parameters)**.
*   **Status**: It runs **Locally** on your laptop. 
*   **Why Local?**: Privacy. A shopkeeper’s sales and profits are a secret. By running the AI locally, no data ever goes to the internet or Google/OpenAI.
*   **The Persona**: We programmed the AI to act as a **"Friendly Nephew" (Bhaiya persona)**. This makes the technology feel helpful and family-like, not cold and computer-ish.

---

## 4. How the System Handles "New Shops"

This is the part about **Multi-Tenancy**:
1.  **Signup**: A new user creates an account. They get a unique **Shop ID**.
2.  **Privacy**: The code says: `WHERE shop_id = ?`. This means if Shop 1 is logged in, the AI is "legally blind" to Shop 2's data.
3.  **Physical Separation**: Your code creates a **separate CSV file** for every new shop automatically.

---

## 5. Summary Flow (Life of a Message)

1.  **User** types: *"Bhaiya, how much stock is left?"*
2.  **Flask** receives the message and identifies the **Shop ID**.
3.  **Vanna AI** translates the message and decides to run the `check_inventory` tool.
4.  **SQL Database** returns the stock for *only* that Shop ID.
5.  **Llama 3.1 (GenAI)** takes that data and says: *"Namaste Bhaiya! You have 50 items left."*
6.  **User** sees the answer on a beautiful, glass-themed screen.

---

## 6. Commands to Run
1.  `ollama run llama3.1` (Starts the AI Brain)
2.  `python app.py` (Starts the Shop Platform)
3.  Open `http://localhost:5000`
