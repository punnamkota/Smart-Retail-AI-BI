import os
import sqlite3
import csv
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pmdarima as pm
import warnings
from typing import Any, Dict, List, Optional, Type
import logging
import re

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger("RetailBI")
warnings.filterwarnings("ignore")

# Vanna Core
from vanna.core.agent import Agent, AgentConfig
from vanna.core.tool import Tool, ToolContext, ToolResult, ToolSchema
from vanna.core.registry import ToolRegistry
from vanna.core.workflow import WorkflowHandler, WorkflowResult
from vanna.core.user import User, RequestContext, UserResolver
from vanna.core.system_prompt import SystemPromptBuilder
from vanna.integrations.local.agent_memory import DemoAgentMemory
from vanna.components import UiComponent, RichTextComponent, SimpleTextComponent

# GenAI Engine
from genai_engine import GenAIEngine

# Pydantic
from pydantic import BaseModel, Field

class ForecastArgs(BaseModel):
    query: str = Field(description="Must be a string. Put 'sales' if asked a forecast query.")

class SarimaForecastTool(Tool[ForecastArgs]):
    """Tool that performs SARIMA time-series forecasting and business summaries."""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._name = "forecast_sales"
        self._description = "CRITICAL TOOL: ALWAYS use this if the user asks for sales prediction, tomorrow's sales, graph generation, or a business summary."
        self.genai = GenAIEngine()

    @property
    def name(self) -> str: return self._name

    @property
    def description(self) -> str: return self._description

    def get_args_schema(self) -> Type[ForecastArgs]: return ForecastArgs

    async def execute(self, context: ToolContext, args: ForecastArgs) -> ToolResult:
        logger.info(f"Executing SARIMA forecast for revenue natively.")
        try:
            shop_id = int(context.id) if hasattr(context, 'id') else 1
            conn = sqlite3.connect(self.db_path)
            # Group by date locally filtering by SHOP
            df = pd.read_sql("SELECT date, SUM(revenue) as target FROM sales_data WHERE shop_id = ? GROUP BY date ORDER BY date ASC", conn, params=(shop_id,))
            conn.close()
            
            df['date'] = pd.to_datetime(df['date'])
            monthly_df = df.set_index('date')['target'].resample('ME').sum().to_frame()
            monthly_df['target'] = monthly_df['target'].clip(lower=0)
            
            if len(monthly_df) < 12:
                return ToolResult(success=False, error="Not enough continuous data for seasonal forecasting.")

            # Log Transform to stabilize variance
            monthly_df['log_target'] = np.log1p(monthly_df['target'])
            
            test_size = 6 if len(monthly_df) >= 18 else max(3, len(monthly_df) // 4)
            if len(monthly_df) <= test_size + 2:
                return ToolResult(success=False, error="Not enough data points for train/test forecast evaluation.")
            train = monthly_df.iloc[:-test_size]
            test = monthly_df.iloc[-test_size:]
            
            logger.info("Running Auto-ARIMA optimization...")
            auto_model = pm.auto_arima(train['log_target'], seasonal=True, m=12, stepwise=True, suppress_warnings=True)
            
            logger.info("Fitting SARIMAX (evaluation model)...")
            eval_model = SARIMAX(train['log_target'], order=auto_model.order, seasonal_order=auto_model.seasonal_order).fit(disp=False)
            
            # Forecast
            forecast_steps = 12 # 12-month forecast as requested
            forecast_res = eval_model.get_forecast(steps=test_size) # Predict on test set for metrics
            forecast_mean = np.maximum(0.0, np.expm1(forecast_res.predicted_mean))
            
            # Metrics
            test_orig = test['target']
            mae = mean_absolute_error(test_orig, forecast_mean)
            rmse = np.sqrt(mean_squared_error(test_orig, forecast_mean))
            non_zero_mask = test_orig > 1.0
            if non_zero_mask.any():
                mape = np.mean(np.abs((test_orig[non_zero_mask] - forecast_mean[non_zero_mask]) / test_orig[non_zero_mask])) * 100
                mape_text = f"{mape:.2f}%"
            else:
                mape = float('nan')
                mape_text = "N/A (insufficient non-zero actuals)"
            
            # Future Forecast should be based on the latest complete history (real-time horizon)
            logger.info("Refitting SARIMAX on full history for future horizon...")
            full_model = SARIMAX(monthly_df['log_target'], order=auto_model.order, seasonal_order=auto_model.seasonal_order).fit(disp=False)
            future_res = full_model.get_forecast(steps=forecast_steps)
            future_mean = np.maximum(0.0, np.expm1(future_res.predicted_mean))
            horizon_start = future_mean.index.min().strftime('%Y-%m')
            horizon_end = future_mean.index.max().strftime('%Y-%m')
            
            # Let GenAI Engine process the future forecast
            metrics_dict = {'mae': mae, 'rmse': rmse, 'mape': mape}
            ai_insights = self.genai.process_forecast(future_mean, metrics_dict)
            
            # Plot
            report_name = "forecast_graph.png"
            plt.figure(figsize=(10, 5))
            plt.plot(monthly_df.index, monthly_df['target'], label='Historical Data', color='blue')
            plt.plot(future_mean.index, future_mean, label='12-Month Forecast', color='orange', linestyle='--')
            plt.title('SARIMA Forecast (Revenue)')
            plt.legend()
            plt.tight_layout()
            plt.savefig(report_name)
            plt.close()
            
            result_text = (
                f"### SARIMA Forecast Results\n"
                f"**Forecast Horizon:** {horizon_start} to {horizon_end}\n"
                f"**Metrics:**\n"
                f"- MAE: {mae:,.2f}\n"
                f"- RMSE: {rmse:,.2f}\n"
                f"- MAPE: {mape_text}\n\n"
                f"{ai_insights}\n\n"
                f"*(Graph saved as {report_name})*"
            )

            return ToolResult(
                success=True,
                result_for_llm=result_text,
                ui_component=UiComponent(
                    rich_component=RichTextComponent(content=result_text, markdown=True),
                    simple_component=SimpleTextComponent(text=result_text)
                )
            )
        except Exception as e:
            return ToolResult(success=False, error=str(e), result_for_llm=f"Error: {e}")

from typing import Optional

class LogSaleArgs(BaseModel):
    product_name: Optional[str] = Field(None, description="The item name")
    quantity_sold: Optional[float] = Field(None, description="Units/Kg sold")
    price: Optional[float] = Field(None, description="Selling price")
    purchase_price: Optional[float] = Field(None, description="Cost price")
    initial_stock: Optional[float] = Field(None, description="Total stock")

_PRODUCT_TOKEN_STOPWORDS = {
    'the', 'a', 'an', 'of', 'and', 'to', 'for', 'at', 'item', 'items',
    'i', 'have', 'with', 'my'
}

_NUMBER_WORD_ALIASES = {
    'zero': '0',
    'one': '1',
    'two': '2',
    'three': '3',
    'four': '4',
    'five': '5',
    'six': '6',
    'seven': '7',
    'eight': '8',
    'nine': '9',
    'ten': '10',
    'half': '0.5',
    'quarter': '0.25',
}

_UNIT_WORD_ALIASES = {
    'litre': 'l',
    'litres': 'l',
    'liter': 'l',
    'liters': 'l',
    'ltr': 'l',
    'ltrs': 'l',
    'kgs': 'kg',
    'kilogram': 'kg',
    'kilograms': 'kg',
    'grams': 'g',
    'gms': 'g',
    'packets': 'packet',
    'pieces': 'piece',
    'units': 'unit',
}

_SALE_QTY_VALUE_PATTERN = r'(?:\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?|half|quarter)'
_SALE_UNIT_PATTERN = r'(?:kilograms?|kgs?|kg|grams?|gms?|gm|g|litres?|liters?|ltrs?|ltr|lts?|lt|l|packets?|pieces?|pcs?|pc|units?|unit)'

_GENERIC_PRODUCT_TOKENS = {
    'product', 'products', 'item', 'items', 'unit', 'units',
    'piece', 'pieces', 'pc', 'pcs', 'packet', 'packets',
    'kg', 'g', 'gm', 'gms', 'ltr', 'litre', 'litres', 'lt', 'lts', 'l',
    'chocolate', 'snack', 'snacks', 'grocery', 'groceries'
}


def _parse_quantity_value(raw_value: Any) -> Optional[float]:
    if raw_value is None:
        return None

    text = str(raw_value).strip().lower()
    text = _NUMBER_WORD_ALIASES.get(text, text)

    frac_match = re.fullmatch(r'(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)', text)
    if frac_match:
        numerator = float(frac_match.group(1))
        denominator = float(frac_match.group(2))
        if denominator == 0:
            return None
        return numerator / denominator

    try:
        return float(text)
    except ValueError:
        return None


def _format_number(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)

    if number.is_integer():
        return str(int(number))
    return f"{number:.2f}".rstrip('0').rstrip('.')


def _get_stock_unit(product_name: str) -> str:
    is_weight = any(w in str(product_name).lower() for w in ['sugar', 'rice', 'dal', 'flour', 'salt', 'oil'])
    return "kg" if is_weight else "units"


def _build_reorder_insight(
    conn: sqlite3.Connection,
    shop_id: int,
    product_name: str,
    current_stock: float,
    reorder_threshold: float,
) -> str:
    stock_val = float(current_stock)
    threshold_val = float(reorder_threshold)
    if stock_val > threshold_val:
        return ""

    unit = _get_stock_unit(product_name)
    start_date = (pd.Timestamp.now() - pd.Timedelta(days=30)).strftime('%Y-%m-%d')
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT COUNT(DISTINCT date) AS sold_days,
               COALESCE(SUM(quantity_sold), 0) AS total_qty
        FROM sales_data
        WHERE shop_id = ?
          AND LOWER(product_name) = LOWER(?)
          AND date >= ?
        """,
        (shop_id, product_name, start_date),
    )
    sold_days, total_qty = cursor.fetchone()
    sold_days = int(sold_days or 0)
    total_qty = float(total_qty or 0.0)

    avg_daily_qty = total_qty / 30.0
    if avg_daily_qty <= 0:
        return f"Low stock: {product_name} has {_format_number(stock_val)} {unit} left. Please reorder soon."

    days_cover = stock_val / avg_daily_qty
    if days_cover <= 1.0:
        action = "reorder immediately (today)"
    elif days_cover <= 2.0:
        action = "plan reorder by tomorrow"
    else:
        action = "reorder soon"

    return (
        f"Low stock: {product_name} has {_format_number(stock_val)} {unit} left "
        f"(about {_format_number(days_cover)} day cover). Please {action}."
    )


def _tokenize_product_name(name: str) -> List[str]:
    cleaned = ''.join(ch if ch.isalnum() else ' ' for ch in str(name).lower())
    base_tokens: List[str] = []
    for tok in cleaned.split():
        if tok in _PRODUCT_TOKEN_STOPWORDS:
            continue

        tok = _NUMBER_WORD_ALIASES.get(tok, tok)
        tok = _UNIT_WORD_ALIASES.get(tok, tok)

        if tok.endswith('s') and len(tok) > 3:
            tok = tok[:-1]

        base_tokens.append(tok)

        mixed_match = re.fullmatch(r'(\d+)([a-z]+)', tok)
        if mixed_match:
            num = mixed_match.group(1)
            unit = _UNIT_WORD_ALIASES.get(mixed_match.group(2), mixed_match.group(2))
            base_tokens.extend([num, unit, f"{num}{unit}"])

    combined_tokens = list(base_tokens)
    for i in range(len(base_tokens) - 1):
        left = base_tokens[i]
        right = _UNIT_WORD_ALIASES.get(base_tokens[i + 1], base_tokens[i + 1])
        if left.isdigit() and right.isalpha():
            combined_tokens.append(f"{left}{right}")

    seen = set()
    deduped: List[str] = []
    for token in combined_tokens:
        if token and token not in seen:
            seen.add(token)
            deduped.append(token)
    return deduped


def _resolve_known_product_row(cursor: sqlite3.Cursor, shop_id: int, raw_name: str):
    if not raw_name:
        return None

    product_name = str(raw_name).strip()
    product_name = re.sub(
        rf'^\s*{_SALE_QTY_VALUE_PATTERN}(?:\s*({_SALE_UNIT_PATTERN})\b)?\s+',
        '',
        product_name,
        flags=re.IGNORECASE,
    )
    product_name = re.sub(r'^\s*of\s+', '', product_name, flags=re.IGNORECASE)
    if not product_name:
        return None

    cursor.execute(
        "SELECT product_name, category, purchase_price, selling_price FROM sales_data WHERE shop_id = ? AND LOWER(product_name) = LOWER(?) ORDER BY date DESC LIMIT 1",
        (shop_id, product_name)
    )
    row = cursor.fetchone()
    if row:
        return row

    cursor.execute(
        "SELECT product_name, category, purchase_price, selling_price FROM sales_data WHERE shop_id = ? AND product_name LIKE ? ORDER BY date DESC LIMIT 1",
        (shop_id, f"%{product_name}%")
    )
    row = cursor.fetchone()
    if row:
        return row

    input_tokens = _tokenize_product_name(product_name)
    if not input_tokens:
        return None

    informative_tokens = [t for t in input_tokens if t not in _GENERIC_PRODUCT_TOKENS]

    cursor.execute("SELECT DISTINCT product_name FROM sales_data WHERE shop_id = ?", (shop_id,))
    candidate_names = [r[0] for r in cursor.fetchall()]

    best_product = None
    best_score = 0

    for candidate in candidate_names:
        candidate_tokens = _tokenize_product_name(candidate)
        if not candidate_tokens:
            continue

        if informative_tokens:
            if not all(token in candidate_tokens for token in informative_tokens):
                continue
        elif not any(token in candidate_tokens for token in input_tokens):
            continue

        score = len(set(input_tokens) & set(candidate_tokens))
        if score > best_score:
            best_score = score
            best_product = candidate

    if not best_product:
        return None

    cursor.execute(
        "SELECT product_name, category, purchase_price, selling_price FROM sales_data WHERE shop_id = ? AND product_name = ? ORDER BY date DESC LIMIT 1",
        (shop_id, best_product)
    )
    return cursor.fetchone()

class LogSaleTool(Tool[LogSaleArgs]):
    """Tool that injects new sale records into the database realtime."""
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._name = "log_sale"
        self._description = "CRITICAL TOOL: YOU MUST EXECUTE THIS if the user talks about selling an item or logging a sale (e.g., '2 milk chocolates at 50/-', 'sold 1 milk', 'logged the sale of 3 bread'). NEVER skip this."

    @property
    def name(self) -> str: return self._name

    @property
    def description(self) -> str: return self._description

    def get_args_schema(self) -> Type[LogSaleArgs]: return LogSaleArgs

    async def execute(self, context: ToolContext, args: LogSaleArgs) -> ToolResult:
        try:
            # Emergency Check: If AI forgot basic info, tell it to ask the user.
            if not args.product_name or args.quantity_sold is None:
                 return ToolResult(success=False, result_for_llm="Please tell item name and quantity. Example: sold 2 dairy milk.")

            sold_qty = float(args.quantity_sold)
            if sold_qty <= 0:
                return ToolResult(success=False, result_for_llm="Quantity must be more than 0.")

            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            shop_id = int(context.id) if hasattr(context, 'id') else 1

            # AUTO-RECOVER PRICE: Resolve only to close known products. Unknown brands should stay unknown.
            row = _resolve_known_product_row(cursor, shop_id, str(args.product_name))
            
            if row:
                matched_prod, category, purchase_price, selling_price = row
                # Keep known product pricing from existing dataset history.
                # Price updates should be handled through a dedicated flow, not ad-hoc sale text.
            else:
                # TRULY NEW PRODUCT - Must ask for info
                if args.price is None or args.purchase_price is None or args.initial_stock is None:
                    unit = _get_stock_unit(args.product_name)
                    unit_label = "kg" if unit == "kg" else "unit"
                    return ToolResult(
                        success=False, 
                        result_for_llm=(
                            f"'{args.product_name}' is a new item. "
                            f"Please share selling price per {unit_label}, purchase price per {unit_label}, and stock in {unit}. "
                            f"Sold quantity noted: {_format_number(sold_qty)} {unit}."
                        )
                    )
                matched_prod = args.product_name.title()
                category = "General"
                selling_price = args.price
                purchase_price = args.purchase_price
                initial_stock_val = float(args.initial_stock)
                
            today = pd.Timestamp.now().strftime('%Y-%m-%d')
            revenue = round(float(sold_qty * selling_price), 2)
            cost = round(float(sold_qty * purchase_price), 2)
            profit = round(float(revenue - cost), 2)
            
            # Keep as floats for precision
            selling_price = round(float(selling_price), 2)
            purchase_price = round(float(purchase_price), 2)
            
            shop_id = int(context.id) if hasattr(context, 'id') else 1
            
            # Determine leftover alert status for insertion
            cursor.execute("SELECT total_stock FROM inventory WHERE product_name = ? AND shop_id = ?", (matched_prod, shop_id))
            inv_row = cursor.fetchone()
            
            # Use provided initial_stock for new items, else assume they have at least what they sold
            current_stock = float(inv_row[0]) if inv_row else initial_stock_val if 'initial_stock_val' in locals() else sold_qty
            stock_after_sale = current_stock - sold_qty

            cursor.execute('''
                INSERT INTO sales_data (date, product_name, category, quantity_sold, purchase_price, selling_price, revenue, cost, profit, stock_remaining, shop_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (today, matched_prod, category, sold_qty, purchase_price, selling_price, revenue, cost, profit, stock_after_sale, shop_id))

            # UPDATE INVENTORY DB
            cursor.execute("UPDATE inventory SET total_stock = total_stock - ? WHERE product_name = ? AND shop_id = ?", (sold_qty, matched_prod, shop_id))
            if cursor.rowcount == 0:
                # Dynamically instantiate new Kirana item into database with user-defined initial stock
                final_stock = max(0.0, initial_stock_val - sold_qty)
                cursor.execute("INSERT INTO inventory (product_name, total_stock, reorder_threshold, shop_id) VALUES (?, ?, ?, ?)", (matched_prod, final_stock, 20, shop_id))
                
            # Determine leftover alert status
            cursor.execute("SELECT total_stock, reorder_threshold FROM inventory WHERE product_name = ? AND shop_id = ?", (matched_prod, shop_id))
            inv_row = cursor.fetchone()
            leftover = float(inv_row[0]) if inv_row else final_stock
            unit = _get_stock_unit(matched_prod)
            reorder_threshold = float(inv_row[1]) if inv_row else 20.0
            
            alert_msg = f"Stock left: {_format_number(leftover)} {unit}."
            if leftover <= reorder_threshold:
                insight = _build_reorder_insight(conn, shop_id, matched_prod, leftover, reorder_threshold)
                if insight:
                    alert_msg += f"\n{insight}"
            
            conn.commit()
            conn.close()
            
            # ... sync logic ...
            csv_path = f'retail_data_shop_{shop_id}.csv'
            file_exists = os.path.exists(csv_path)
            with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(['date','product_name','category','quantity_sold','purchase_price','selling_price','revenue','cost','profit','stock_remaining','shop_id'])
                writer.writerow([today, matched_prod, category, sold_qty, purchase_price, selling_price, revenue, cost, profit, leftover, shop_id])
            
            msg = (
                f"Sale saved: {_format_number(sold_qty)} {unit} {matched_prod} at ₹{_format_number(selling_price)} each. "
                f"{alert_msg}"
            )
            return ToolResult(
                success=True,
                result_for_llm=msg
            )
        except Exception as e:
            return ToolResult(success=False, error=str(e), result_for_llm=str(e))

class CheckInventoryArgs(BaseModel):
    query: str = Field(description="Must be a string. Put 'all' to check the entire inventory. Put a specific product name (e.g. 'milk') if asked about a specific item.")

class CheckInventoryTool(Tool[CheckInventoryArgs]):
    """Checks the leftover stock and inventory alerts."""
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._name = "check_inventory"
        self._description = "CRITICAL TOOL: YOU MUST RUN THIS if the user asks about stock, inventory, or leftovers. Required for all inventory queries."

    @property
    def name(self) -> str: return self._name
    @property
    def description(self) -> str: return self._description
    def get_args_schema(self) -> Type[CheckInventoryArgs]: return CheckInventoryArgs

    async def execute(self, context: ToolContext, args: CheckInventoryArgs) -> ToolResult:
        conn = None
        try:
            shop_id = int(context.id) if hasattr(context, 'id') else 1
            conn = sqlite3.connect(self.db_path)
            df_all = pd.read_sql(
                "SELECT product_name, total_stock, reorder_threshold FROM inventory WHERE shop_id = ? ORDER BY total_stock ASC",
                conn,
                params=(shop_id,)
            )

            query_value = (args.query or "").strip().lower()
            if query_value and query_value != 'all':
                # First try direct phrase match on full query.
                df = pd.read_sql(
                    "SELECT product_name, total_stock, reorder_threshold FROM inventory WHERE shop_id = ? AND LOWER(product_name) LIKE ? ORDER BY total_stock ASC",
                    conn,
                    params=(shop_id, f"%{query_value}%")
                )

                if df.empty and not df_all.empty:
                    ignore_tokens = {
                        'how', 'many', 'much', 'left', 'over', 'leftover', 'remaining',
                        'stock', 'inventory', 'available', 'check', 'show', 'what',
                        'is', 'are', 'for', 'of', 'my'
                    }
                    raw_tokens = [t for t in _tokenize_product_name(query_value) if t not in ignore_tokens]
                    informative_tokens = [t for t in raw_tokens if t not in _GENERIC_PRODUCT_TOKENS]
                    search_tokens = informative_tokens if informative_tokens else raw_tokens

                    matched_rows = []
                    best_score = 0

                    if search_tokens:
                        for _, row in df_all.iterrows():
                            product_tokens = set(_tokenize_product_name(str(row['product_name'])))
                            score = sum(1 for token in search_tokens if token in product_tokens)
                            if score > 0:
                                if score > best_score:
                                    best_score = score
                                    matched_rows = [row.to_dict()]
                                elif score == best_score:
                                    matched_rows.append(row.to_dict())

                    if matched_rows:
                        df = pd.DataFrame(matched_rows)
                    else:
                        df = pd.DataFrame(columns=df_all.columns)
            else:
                df = df_all
            
            if df.empty:
                return ToolResult(success=False, result_for_llm="No stock found for this item.")
            
            summary = ""
            low_stock_insights: List[str] = []
            for _, r in df.iterrows():
                is_low = float(r['total_stock']) <= float(r['reorder_threshold'])
                icon = "Low" if is_low else "OK"
                pname = str(r['product_name'])
                unit = _get_stock_unit(pname)
                summary += f"- {pname}: {_format_number(r['total_stock'])} {unit} ({icon})\n"

                if is_low:
                    insight = _build_reorder_insight(
                        conn=conn,
                        shop_id=shop_id,
                        product_name=pname,
                        current_stock=float(r['total_stock']),
                        reorder_threshold=float(r['reorder_threshold']),
                    )
                    if insight:
                        low_stock_insights.append(insight)

            insight_block = ""
            if low_stock_insights:
                insight_block = "\nLow stock alerts:\n" + "\n".join(f"- {line}" for line in low_stock_insights)
            
            msg = (
                f"Current stock:\n{summary}"
                f"{insight_block}"
            )
            return ToolResult(success=True, result_for_llm=msg)
        except Exception as e:
            return ToolResult(success=False, result_for_llm=f"Error checking inventory: {str(e)}")
        finally:
            if conn is not None:
                conn.close()

class AnalyzeHistoricalArgs(BaseModel):
    target_period: str = Field(description="The exact time period to analyze. Formats: 'YYYY', 'YYYY-MM', or 'YYYY-MM-DD'. Extract this exactly from the user query.")
    include_graph: bool = Field(default=True, description="Whether to generate a chart. Set to False if user says 'don't show graph' or 'just text'.")

class AnalyzeHistoricalTool(Tool[AnalyzeHistoricalArgs]):
    """Generates charts and historical analysis for a given day, month, or year."""
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._name = "analyze_historical_sales"
        self._description = "CRITICAL TOOL: Use this to generate graphs and analyze sales/profits for a specific past date, month, or year."

    @property
    def name(self) -> str: return self._name
    @property
    def description(self) -> str: return self._description
    def get_args_schema(self) -> Type[AnalyzeHistoricalArgs]: return AnalyzeHistoricalArgs

    async def execute(self, context: ToolContext, args: AnalyzeHistoricalArgs) -> ToolResult:
        try:
            shop_id = int(context.id) if hasattr(context, 'id') else 1
            conn = sqlite3.connect(self.db_path)
            query = "SELECT date, product_name, SUM(revenue) as rev, SUM(profit) as prof FROM sales_data WHERE date LIKE ? AND shop_id = ? GROUP BY date, product_name ORDER BY date ASC"
            df = pd.read_sql(query, conn, params=(f"{args.target_period}%", shop_id))
            conn.close()
            
            if df.empty:
                return ToolResult(success=False, result_for_llm=f"No sales data found for the requested period: {args.target_period}.")
                
            total_rev = df['rev'].sum()
            total_prof = df['prof'].sum()
            top_product = df.groupby('product_name')['rev'].sum().idxmax()
            
            if args.include_graph:
                plt.figure(figsize=(9, 4.5))
                unique_dates = df['date'].nunique()
                
                # Setup dark aesthetically pleasing chart
                ax = plt.gca()
                ax.set_facecolor('#0B0F19')
                plt.gcf().patch.set_facecolor('#0B0F19')
                ax.tick_params(colors='white')
                for spine in ax.spines.values(): spine.set_edgecolor('#141928')
                
                if unique_dates > 1:
                    # Time Series Line Chart
                    time_df = df.groupby('date')[['rev', 'prof']].sum()
                    time_df.index = pd.to_datetime(time_df.index)
                    plt.plot(time_df.index, time_df['rev'], label='Total Revenue', color='#00f0ff', linewidth=2)
                    plt.plot(time_df.index, time_df['prof'], label='Total Profit', color='#8a2be2', linestyle='-', linewidth=2)
                    plt.title(f"Sales & Profits Trend ({args.target_period})", color='white', pad=15)
                    plt.xticks(rotation=45)
                else:
                    # Static Day Bar Chart
                    prod_df = df.groupby('product_name')[['rev', 'prof']].sum()
                    x = np.arange(len(prod_df))
                    width = 0.35
                    plt.bar(x - width/2, prod_df['rev'], width, label='Revenue', color='#00f0ff', edgecolor='black')
                    plt.bar(x + width/2, prod_df['prof'], width, label='Profit', color='#8a2be2', edgecolor='black')
                    plt.xticks(x, prod_df.index, rotation=45, color='white')
                    plt.title(f"Product Performance on {args.target_period}", color='white', pad=15)

                plt.legend(facecolor='#141928', edgecolor='#8e9bb0', labelcolor='white')
                plt.tight_layout()
                plt.savefig("historical_graph.png", dpi=100) # Saved for web interceptor
                plt.close()
            
            msg = (f"Analysis for {args.target_period}: Found ₹{total_rev:,.2f} total revenue and ₹{total_prof:,.2f} total profit. "
                   f"The best selling item was {top_product}. "
                   f"{'A graph was generated for you.' if args.include_graph else 'No graph was requested.'} "
                   f"Write a 2-3 sentence professional English explanation summarizing this performance directly to the user.")
                   
            return ToolResult(success=True, result_for_llm=msg)
        except Exception as e:
            return ToolResult(success=False, error=str(e), result_for_llm=f"Error plotting data: {e}")

class BIRetailSystemPromptBuilder(SystemPromptBuilder):
    async def build_system_prompt(self, user: User, tools: List[ToolSchema]) -> str:
        prompt = (
            "You are SmartRetail AI, a helpful Kirana shop assistant. Speak in short, friendly English. Call the user 'Bhaiya'.\n"
            "STRICT RULES:\n"
            "1. The user's message will ALWAYS start with TODAY'S DATE and a CATALOG of products with their prices.\n"
            "2. If the user says they SOLD something (e.g. 'sold 5 sugar', 'becha 2 rice'), IMMEDIATELY call `log_sale` using the price from the CATALOG. DO NOT ask for the price.\n"
            "3. If the product is NOT in the catalog at all, then ask for price, purchase price, and stock count.\n"
            "4. If the user asks about TODAY'S profit, sales, or items, call `analyze_historical_sales` with today's date from the message.\n"
            "5. If the user asks about STOCK or INVENTORY, call `check_inventory`.\n"
            "6. NEVER show JSON, code, or technical output. Respond in plain friendly English only.\n"
            "7. NEVER say 'I cannot', 'I don't know', or ask for info already in the catalog.\n"
        )
        for t in tools:
            prompt += f"- {t.name}: {t.description}\n"
        return prompt

class BIRetailWorkflowHandler(WorkflowHandler):
    async def get_starter_ui(self, agent: Agent, user: User, conversation: Any) -> Optional[List[UiComponent]]:
        return [UiComponent(rich_component=RichTextComponent(content="# Retail BI & Prediction Assistant\nAsk me about your sales, profits, or request a business summary/forecast.", markdown=True))]
    async def try_handle(self, agent: Agent, user: User, conversation: Any, message: str) -> WorkflowResult:
        return WorkflowResult(should_skip_llm=False)

def create_bi_agent():
    from vanna.integrations.ollama import OllamaLlmService
    from vanna.integrations.sqlite.sql_runner import SqliteRunner
    from vanna.tools.run_sql import RunSqlTool
    from vanna.integrations.local import LocalFileSystem
    
    # --- LOCAL MODE: Llama 3.1 ---
    # os.environ["GOOGLE_API_KEY"] = "AIzaSyAFyEMrh-qk1a34aGt-HPmg4v-LKugqnRU"
    llm = OllamaLlmService(model="llama3.1") 
    db_path = 'retail_bi.db'
    registry = ToolRegistry()
    # registry.register_local_tool(SarimaForecastTool(db_path), access_groups=[]) # Temporarily disabled for stability
    registry.register_local_tool(LogSaleTool(db_path), access_groups=[])
    registry.register_local_tool(CheckInventoryTool(db_path), access_groups=[])
    registry.register_local_tool(AnalyzeHistoricalTool(db_path), access_groups=[])
    
    class SimpleResolver(UserResolver):
        async def resolve_user(self, ctx): return User(id="admin", username="Admin", group_memberships=[])

    return Agent(
        llm_service=llm,
        tool_registry=registry,
        user_resolver=SimpleResolver(),
        agent_memory=DemoAgentMemory(),
        workflow_handler=BIRetailWorkflowHandler(),
        system_prompt_builder=BIRetailSystemPromptBuilder(),
        config=AgentConfig(stream_responses=True)
    )

def run_retail_bi_web():
    from flask import Flask, request, jsonify, render_template, session, redirect, url_for
    import asyncio
    import base64
    import os
    
    print("\nStarting Stunning Retail BI App on http://localhost:5000\n")
    agent = create_bi_agent()
    response_writer = GenAIEngine()
    from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
    from werkzeug.security import generate_password_hash, check_password_hash
    from werkzeug.utils import secure_filename
    
    app = Flask(__name__)
    app.secret_key = os.urandom(24)
    pending_new_items: Dict[str, Dict[str, Any]] = {}

    def ensure_database_schema() -> None:
        conn = sqlite3.connect('retail_bi.db')
        c = conn.cursor()

        c.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE,
                password TEXT,
                shop_name TEXT,
                google_id TEXT
            )
            """
        )

        c.execute(
            """
            CREATE TABLE IF NOT EXISTS sales_data (
                date TEXT,
                product_name TEXT,
                category TEXT,
                quantity_sold REAL,
                purchase_price REAL,
                selling_price REAL,
                revenue REAL,
                cost REAL,
                profit REAL,
                stock_remaining REAL DEFAULT 0,
                shop_id INTEGER DEFAULT 1
            )
            """
        )

        sales_cols = [row[1] for row in c.execute("PRAGMA table_info(sales_data)").fetchall()]
        if 'stock_remaining' not in sales_cols:
            c.execute("ALTER TABLE sales_data ADD COLUMN stock_remaining REAL DEFAULT 0")
        if 'shop_id' not in sales_cols:
            c.execute("ALTER TABLE sales_data ADD COLUMN shop_id INTEGER DEFAULT 1")

        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='inventory'")
        inventory_exists = c.fetchone() is not None

        if not inventory_exists:
            c.execute(
                """
                CREATE TABLE inventory (
                    product_name TEXT NOT NULL,
                    total_stock REAL DEFAULT 0,
                    reorder_threshold REAL DEFAULT 20,
                    shop_id INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY (product_name, shop_id)
                )
                """
            )
        else:
            inv_cols_info = c.execute("PRAGMA table_info(inventory)").fetchall()
            inv_col_names = [row[1] for row in inv_cols_info]
            inv_pk_cols = [row[1] for row in sorted(inv_cols_info, key=lambda x: x[5]) if row[5] > 0]

            needs_migration = ('shop_id' not in inv_col_names) or (inv_pk_cols != ['product_name', 'shop_id'])
            if needs_migration:
                c.execute("DROP TABLE IF EXISTS inventory_new")
                c.execute(
                    """
                    CREATE TABLE inventory_new (
                        product_name TEXT NOT NULL,
                        total_stock REAL DEFAULT 0,
                        reorder_threshold REAL DEFAULT 20,
                        shop_id INTEGER NOT NULL DEFAULT 1,
                        PRIMARY KEY (product_name, shop_id)
                    )
                    """
                )

                if 'shop_id' in inv_col_names:
                    c.execute(
                        """
                        INSERT OR IGNORE INTO inventory_new (product_name, total_stock, reorder_threshold, shop_id)
                        SELECT product_name,
                               COALESCE(total_stock, 0),
                               COALESCE(reorder_threshold, 20),
                               COALESCE(shop_id, 1)
                        FROM inventory
                        """
                    )
                else:
                    c.execute(
                        """
                        INSERT OR IGNORE INTO inventory_new (product_name, total_stock, reorder_threshold, shop_id)
                        SELECT product_name,
                               COALESCE(total_stock, 0),
                               COALESCE(reorder_threshold, 20),
                               1
                        FROM inventory
                        """
                    )

                c.execute("DROP TABLE inventory")
                c.execute("ALTER TABLE inventory_new RENAME TO inventory")

        conn.commit()
        conn.close()

    ensure_database_schema()
    
    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view = 'login'

    class ShopUser(UserMixin):
        def __init__(self, id, email, shop_name):
            self.id = id
            self.email = email
            self.shop_name = shop_name

    @login_manager.user_loader
    def load_user(user_id):
        conn = sqlite3.connect('retail_bi.db')
        c = conn.cursor()
        c.execute("SELECT id, email, shop_name FROM users WHERE id = ?", (user_id,))
        u = c.fetchone()
        conn.close()
        if u: return ShopUser(u[0], u[1], u[2])
        return None

    @app.route('/signup', methods=['GET', 'POST'])
    def signup():
        if request.method == 'POST':
            email = request.form.get('email')
            password = request.form.get('password')
            shop = request.form.get('shop_name')
            hashed = generate_password_hash(password)
            conn = sqlite3.connect('retail_bi.db')
            c = conn.cursor()
            try:
                c.execute("INSERT INTO users (email, password, shop_name) VALUES (?, ?, ?)", (email, hashed, shop))
                conn.commit()
                return redirect(url_for('login'))
            except Exception as e: return f"Error: {e}"
            finally: conn.close()
        return render_template('signup.html')

    @app.route('/login', methods=['GET', 'POST'])
    def login():
        if request.method == 'POST':
            email = request.form.get('email')
            password = request.form.get('password')
            conn = sqlite3.connect('retail_bi.db')
            c = conn.cursor()
            c.execute("SELECT id, email, password, shop_name FROM users WHERE email = ?", (email,))
            u = c.fetchone()
            conn.close()
            if u and check_password_hash(u[2], password):
                user = ShopUser(u[0], u[1], u[3])
                login_user(user)
                return redirect(url_for('index'))
            return render_template('login.html', error="Invalid Email or Password")
        return render_template('login.html')

    @app.route('/logout')
    def logout():
        session.pop('logged_in', None)
        return redirect(url_for('login'))

    @app.route('/')
    @login_required
    def index():
        return render_template('index.html', user=current_user)

    @app.route('/api/upload-dataset', methods=['POST'])
    @login_required
    def upload_dataset():
        def _ai_text_local(text: str) -> str:
            return response_writer.rewrite_response(text, "upload dataset")

        upload_file = request.files.get('file')
        if upload_file is None or not upload_file.filename:
            return jsonify([{"type": "text", "content": _ai_text_local("Please select a CSV or Excel file to upload.")}]), 400

        filename = secure_filename(upload_file.filename)
        ext = os.path.splitext(filename)[1].lower()
        if ext not in {'.csv', '.xlsx', '.xls'}:
            return jsonify([{"type": "text", "content": _ai_text_local("Only CSV, XLSX, or XLS files are supported.")}]), 400

        try:
            upload_file.stream.seek(0)
            if ext == '.csv':
                raw_df = pd.read_csv(upload_file)
            else:
                raw_df = pd.read_excel(upload_file)
        except Exception as e:
            return jsonify([{"type": "text", "content": _ai_text_local(f"Could not read the dataset file. Error: {e}")}]), 400

        if raw_df is None or raw_df.empty:
            return jsonify([{"type": "text", "content": _ai_text_local("Uploaded file is empty. Please upload a valid dataset.")}]), 400

        df = raw_df.copy()
        df.columns = [re.sub(r'[^a-z0-9]+', '_', str(col).strip().lower()).strip('_') for col in df.columns]

        def pick_column(candidates: List[str]) -> Optional[str]:
            for col in candidates:
                if col in df.columns:
                    return col
            return None

        date_col = pick_column(['date', 'sale_date', 'transaction_date', 'invoice_date'])
        product_col = pick_column(['product_name', 'product', 'item', 'item_name', 'name'])
        category_col = pick_column(['category', 'family', 'type'])
        qty_col = pick_column(['quantity_sold', 'quantity', 'qty', 'sold_qty', 'units_sold', 'kg_sold'])
        purchase_col = pick_column(['purchase_price', 'cost_price', 'buy_price', 'cost', 'cp'])
        selling_col = pick_column(['selling_price', 'sale_price', 'sell_price', 'price', 'sp'])
        stock_col = pick_column(['stock_remaining', 'stock', 'available_stock', 'stock_left'])

        missing_required = []
        if not date_col: missing_required.append('date')
        if not product_col: missing_required.append('product name')
        if not qty_col: missing_required.append('quantity sold')
        if not purchase_col: missing_required.append('purchase price')
        if not selling_col: missing_required.append('selling price')
        if missing_required:
            return jsonify([{"type": "text", "content": _ai_text_local("Missing required columns: " + ', '.join(missing_required))}]), 400

        def numeric_series(series: pd.Series) -> pd.Series:
            cleaned = series.astype(str).str.replace(r'[^0-9.\-/]', '', regex=True)
            return cleaned.apply(_parse_quantity_value)

        prepared = pd.DataFrame()
        prepared['date'] = pd.to_datetime(df[date_col], errors='coerce')
        prepared['product_name'] = df[product_col].astype(str).str.strip()
        prepared['category'] = df[category_col].astype(str).str.strip() if category_col else 'General'
        prepared['quantity_sold'] = numeric_series(df[qty_col])
        prepared['purchase_price'] = pd.to_numeric(
            df[purchase_col].astype(str).str.replace(r'[^0-9.\-]', '', regex=True),
            errors='coerce'
        )
        prepared['selling_price'] = pd.to_numeric(
            df[selling_col].astype(str).str.replace(r'[^0-9.\-]', '', regex=True),
            errors='coerce'
        )
        if stock_col:
            prepared['stock_remaining'] = pd.to_numeric(
                df[stock_col].astype(str).str.replace(r'[^0-9.\-]', '', regex=True),
                errors='coerce'
            )
        else:
            prepared['stock_remaining'] = np.nan

        prepared = prepared.dropna(subset=['date', 'product_name', 'quantity_sold', 'purchase_price', 'selling_price'])
        prepared = prepared[prepared['quantity_sold'] > 0]
        prepared['category'] = prepared['category'].replace('', 'General').fillna('General')
        prepared['date'] = prepared['date'].dt.strftime('%Y-%m-%d')
        prepared['revenue'] = (prepared['quantity_sold'] * prepared['selling_price']).round(2)
        prepared['cost'] = (prepared['quantity_sold'] * prepared['purchase_price']).round(2)
        prepared['profit'] = (prepared['revenue'] - prepared['cost']).round(2)
        prepared['stock_remaining'] = prepared['stock_remaining'].fillna(0.0).clip(lower=0.0)

        shop_id = int(current_user.id)
        prepared['shop_id'] = shop_id

        if prepared.empty:
            return jsonify([{"type": "text", "content": _ai_text_local("No valid rows found after cleaning. Please check your dataset format.")}]), 400

        conn = sqlite3.connect('retail_bi.db')
        cursor = conn.cursor()
        try:
            prepared[['date', 'product_name', 'category', 'quantity_sold', 'purchase_price', 'selling_price', 'revenue', 'cost', 'profit', 'stock_remaining', 'shop_id']].to_sql(
                'sales_data',
                conn,
                if_exists='append',
                index=False,
            )

            grouped = prepared.sort_values('date').groupby('product_name', as_index=False)
            for _, grp in grouped:
                pname = str(grp['product_name'].iloc[0]).strip()
                last_stock = grp['stock_remaining'].replace(0, np.nan).dropna()
                if not last_stock.empty:
                    total_stock = float(last_stock.iloc[-1])
                else:
                    total_stock = float(max(20.0, grp['quantity_sold'].sum() * 1.5))

                reorder_threshold = float(max(5.0, grp['quantity_sold'].tail(min(30, len(grp))).mean() * 2.0))

                cursor.execute(
                    """
                    INSERT INTO inventory (product_name, total_stock, reorder_threshold, shop_id)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(product_name, shop_id)
                    DO UPDATE SET
                        total_stock = excluded.total_stock,
                        reorder_threshold = excluded.reorder_threshold
                    """,
                    (pname, total_stock, reorder_threshold, shop_id),
                )

            conn.commit()
        except Exception as e:
            conn.rollback()
            return jsonify([{"type": "text", "content": _ai_text_local(f"Dataset import failed. Error: {e}")}]), 500
        finally:
            conn.close()

        shop_csv = f'retail_data_shop_{shop_id}.csv'
        csv_exists = os.path.exists(shop_csv)
        prepared[['date', 'product_name', 'category', 'quantity_sold', 'purchase_price', 'selling_price', 'revenue', 'cost', 'profit', 'stock_remaining', 'shop_id']].to_csv(
            shop_csv,
            mode='a',
            header=not csv_exists,
            index=False,
        )

        unique_products = prepared['product_name'].nunique()
        imported_rows = len(prepared)
        return jsonify([
            {
                "type": "text",
                "content": _ai_text_local(
                    f"Dataset uploaded successfully for your shop. Imported {imported_rows} rows across {unique_products} products. "
                    f"Your inventory and sales history are now ready for chat analytics."
                )
            }
        ])

    @app.route('/api/chat', methods=['POST'])
    @login_required
    def chat():
        import datetime, base64, re, json
        user_message = request.json.get('message', '').strip()
        def _ai_text(text: str) -> str:
            return response_writer.rewrite_response(text, user_message)

        if not user_message:
            return jsonify([{"type": "text", "content": _ai_text("Please type your message.")}])

        shop_id = int(current_user.id)
        v_user = User(id=str(shop_id), username=current_user.email)
        pending_key = str(current_user.id)

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        today_str = datetime.datetime.now().strftime('%Y-%m-%d')
        msg = user_message.lower()

        # ── INTENT: SIMPLE GREETING ───────────────────────────────────────────
        if re.fullmatch(r'\s*(hi|hello|hey|namaste|good\s+morning|good\s+afternoon|good\s+evening)\s*[.!?]*\s*', msg, re.IGNORECASE):
            greet_text = (
                f"Namaste Bhaiya! Aaj {today_str} hai. "
                "Bolo, sale likhna hai ya stock check karna hai?"
            )
            return jsonify([{"type": "text", "content": _ai_text(greet_text)}])

        def _extract_numeric_value(patterns: List[str], text: str) -> Optional[float]:
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    try:
                        return float(match.group(1))
                    except (TypeError, ValueError):
                        continue
            return None

        def _extract_quantity_value(patterns: List[str], text: str) -> Optional[float]:
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    qty = _parse_quantity_value(match.group(1))
                    if qty is not None:
                        return qty
            return None

        def _log_sale_and_respond(item: str, qty: float):
            res = loop.run_until_complete(
                LogSaleTool('retail_bi.db').execute(v_user, LogSaleArgs(product_name=item, quantity_sold=float(qty)))
            )
            if res.success:
                session.pop('pending_new_item', None)
                pending_new_items.pop(pending_key, None)
            elif "NEW item" in (res.result_for_llm or ""):
                session['pending_new_item'] = {
                    'product_name': item,
                    'quantity_sold': float(qty),
                    'price': None,
                    'purchase_price': None,
                    'initial_stock': None
                }
                pending_new_items[pending_key] = session['pending_new_item']

            components = [{"type": "text", "content": _ai_text(res.result_for_llm)}]
            for fn in ["historical_graph.png"]:
                if os.path.exists(fn):
                    with open(fn, "rb") as f:
                        components.append({"type": "image", "content": base64.b64encode(f.read()).decode()})
                    os.remove(fn)
            return jsonify(components)

        pending_new_item = session.get('pending_new_item') or pending_new_items.get(pending_key)
        if pending_new_item and session.get('pending_new_item') is None:
            session['pending_new_item'] = pending_new_item
        if pending_new_item:
            # If user explicitly starts a new known sale, drop pending context and process the new sale.
            explicit_sale_match = re.search(
                rf'(?:sold?|becha|sell|selling)\s+(?P<qty>{_SALE_QTY_VALUE_PATTERN})(?:\s*(?P<unit>{_SALE_UNIT_PATTERN})\b)?\s*(?:of\s+)?(?P<item>[\w][\w\s]{{0,30}})',
                msg,
                re.IGNORECASE
            )
            if explicit_sale_match:
                explicit_item_raw = explicit_sale_match.group('item').strip()
                explicit_filler = {'now','please','today','just','kindly','bhaiya','na','re','yaar','man','hai','ka','ko'}
                explicit_words = [w for w in explicit_item_raw.split() if w.lower() not in explicit_filler]
                explicit_item = ' '.join(explicit_words).strip()
                explicit_known_product = None
                conn_switch = None
                try:
                    conn_switch = sqlite3.connect('retail_bi.db')
                    c_switch = conn_switch.cursor()
                    switch_row = _resolve_known_product_row(c_switch, shop_id, explicit_item)
                    explicit_known_product = switch_row[0] if switch_row else None
                except Exception:
                    explicit_known_product = None
                finally:
                    if conn_switch is not None:
                        conn_switch.close()

                pending_product = str(pending_new_item.get('product_name', '')).strip().lower()
                if explicit_known_product and explicit_known_product.strip().lower() != pending_product:
                    session.pop('pending_new_item', None)
                    pending_new_items.pop(pending_key, None)
                    pending_new_item = None

            if pending_new_item:
                if re.search(r'\b(cancel|clear|stop|forget)\b', msg):
                    session.pop('pending_new_item', None)
                    pending_new_items.pop(pending_key, None)
                    return jsonify([{"type": "text", "content": _ai_text("New item entry cancelled. You can start again.")}])

                product_name = str(pending_new_item.get('product_name', '')).strip()
                if not product_name:
                    session.pop('pending_new_item', None)
                    pending_new_items.pop(pending_key, None)
                else:
                    selling_price = _extract_numeric_value([
                        r'\bselling\s*prices?\s*(?:is|are|=|:)?\s*₹?\s*(\d+(?:\.\d+)?)',
                        r'\bsale\s*prices?\s*(?:is|are|=|:)?\s*₹?\s*(\d+(?:\.\d+)?)',
                        r'\bsp\s*(?:is|=|:)?\s*₹?\s*(\d+(?:\.\d+)?)'
                    ], msg)
                    purchase_price = _extract_numeric_value([
                        r'\bpurchase\s*price\s*(?:is|=|:)?\s*₹?\s*(\d+(?:\.\d+)?)',
                        r'\bcost\s*price\s*(?:is|=|:)?\s*₹?\s*(\d+(?:\.\d+)?)',
                        r'\bbought(?:\s+it)?\s+for\s*₹?\s*(\d+(?:\.\d+)?)',
                        r'\bwe\s+bought\s+it\s+for\s*₹?\s*(\d+(?:\.\d+)?)',
                        r'\bcp\s*(?:is|=|:)?\s*₹?\s*(\d+(?:\.\d+)?)'
                    ], msg)
                    available_stock = _extract_numeric_value([
                        r'\bavailable\s*stock\s*(?:is|=|:)?\s*(\d+(?:\.\d+)?)',
                        r'\bstock\s*available\s*(?:is|=|:)?\s*(\d+(?:\.\d+)?)',
                        r'\bstock\s*(?:is|=|:)?\s*(\d+(?:\.\d+)?)',
                        r'\bhaving\s*(\d+(?:\.\d+)?)\s*(?:packets?|units?|pcs?|pieces?|kgs?|kg|gms?|litres?|lts?)?\s*available\b',
                        r'\b(\d+(?:\.\d+)?)\s*(?:packets?|units?|pcs?|pieces?|kgs?|kg|gms?|litres?|lts?)\s*available\b',
                        r'\bwe\s+have\s*(\d+(?:\.\d+)?)\b'
                    ], msg)
                    sold_quantity = _extract_quantity_value([
                        rf'\bquantity\s*sold\s*(?:is|=|:)?\s*({_SALE_QTY_VALUE_PATTERN})\b',
                        rf'\bsold\s*quantity\s*(?:is|=|:)?\s*({_SALE_QTY_VALUE_PATTERN})\b',
                        rf'\bqty\s*(?:is|=|:)?\s*({_SALE_QTY_VALUE_PATTERN})\b',
                        rf'\bquantity\s*(?:is|=|:)?\s*({_SALE_QTY_VALUE_PATTERN})\b',
                        rf'\bsold\s+({_SALE_QTY_VALUE_PATTERN})\b'
                    ], msg)

                    if selling_price is not None:
                        pending_new_item['price'] = round(float(selling_price), 2)
                    if purchase_price is not None:
                        pending_new_item['purchase_price'] = round(float(purchase_price), 2)
                    if available_stock is not None:
                        pending_new_item['initial_stock'] = max(0.0, float(available_stock))
                    if sold_quantity is not None and pending_new_item.get('quantity_sold') is None:
                        pending_new_item['quantity_sold'] = sold_quantity if sold_quantity > 0 else None

                    quantity_sold = pending_new_item.get('quantity_sold')
                    final_selling_price = pending_new_item.get('price')
                    final_purchase_price = pending_new_item.get('purchase_price')
                    final_stock = pending_new_item.get('initial_stock')

                    if quantity_sold is not None and final_selling_price is not None and final_purchase_price is not None and final_stock is not None:
                        res = loop.run_until_complete(
                            LogSaleTool('retail_bi.db').execute(
                                v_user,
                                LogSaleArgs(
                                    product_name=product_name,
                                    quantity_sold=float(quantity_sold),
                                    price=float(final_selling_price),
                                    purchase_price=float(final_purchase_price),
                                    initial_stock=float(final_stock)
                                )
                            )
                        )
                        if res.success:
                            session.pop('pending_new_item', None)
                            pending_new_items.pop(pending_key, None)
                        else:
                            session['pending_new_item'] = pending_new_item
                            pending_new_items[pending_key] = pending_new_item
                        return jsonify([{"type": "text", "content": _ai_text(res.result_for_llm)}])

                    session['pending_new_item'] = pending_new_item
                    pending_new_items[pending_key] = pending_new_item
                    missing_fields = []
                    if pending_new_item.get('quantity_sold') is None:
                        missing_fields.append('sold quantity')
                    if pending_new_item.get('price') is None:
                        missing_fields.append('selling price per unit')
                    if pending_new_item.get('purchase_price') is None:
                        missing_fields.append('purchase price per unit')
                    if pending_new_item.get('initial_stock') is None:
                        missing_fields.append('available stock')
                    missing_text = ', '.join(missing_fields)
                    return jsonify([{"type": "text", "content": _ai_text(f"Noted for '{product_name}'. Please share: {missing_text}.")}])

        # ── INTENT 0: YESTERDAY SOLD ITEMS LIST ─────────────────────────────────
        if re.search(r'\b(yesterday|kal)\b', msg) and \
           re.search(r'\b(items?|products?)\b', msg) and \
           re.search(r'\b(sold|sales?)\b', msg):
            import datetime as dt
            yday = (dt.datetime.now() - dt.timedelta(days=1)).strftime('%Y-%m-%d')
            try:
                conn = sqlite3.connect('retail_bi.db')
                df_items = pd.read_sql(
                    """
                    SELECT product_name,
                           SUM(quantity_sold) AS qty,
                           SUM(revenue) AS revenue,
                           SUM(profit) AS profit
                    FROM sales_data
                    WHERE date = ? AND shop_id = ?
                    GROUP BY product_name
                    ORDER BY qty DESC
                    """,
                    conn,
                    params=(yday, shop_id)
                )
                conn.close()

                if df_items.empty:
                    return jsonify([{"type": "text", "content": _ai_text(f"No items were sold on {yday}.")}])

                lines = []
                for _, row in df_items.iterrows():
                    pname = str(row['product_name'])
                    is_weight = any(w in pname.lower() for w in ['sugar', 'rice', 'dal', 'flour', 'salt', 'oil'])
                    unit = "kg" if is_weight else "units"
                    lines.append(
                        f"- {pname}: {_format_number(row['qty'])} {unit} (Revenue ₹{_format_number(row['revenue'])}, Profit ₹{_format_number(row['profit'])})"
                    )

                backend_text = f"Items sold on {yday}:\n" + "\n".join(lines)
                return jsonify([{"type": "text", "content": _ai_text(backend_text)}])
            except Exception as report_err:
                logger.error(f"Yesterday items query failed: {report_err}")
                return jsonify([{"type": "text", "content": _ai_text("I could not fetch yesterday item details right now. Please try again.")}])

        # ── INTENT 1: LOG A SALE ────────────────────────────────────────────────
        sale_match = re.search(
            rf'(?:sold?|becha|sell|selling)\s+(?P<qty>{_SALE_QTY_VALUE_PATTERN})(?:\s*(?P<unit>{_SALE_UNIT_PATTERN})\b)?\s*(?:of\s+)?(?P<item>[\w][\w\s]{{0,30}})',
            msg, re.IGNORECASE
        )
        if sale_match:
            qty = _parse_quantity_value(sale_match.group('qty'))
            if qty is None or qty <= 0:
                return jsonify([{"type": "text", "content": _ai_text("Please give a valid quantity like 2, 0.5, or 1/2.")}])
            item_raw = sale_match.group('item').strip()
            filler = {'now','please','today','just','kindly','bhaiya','na','re','yaar','man','hai','ka','ko'}
            words = [w for w in item_raw.split() if w.lower() not in filler]
            item = ' '.join(words).strip()
            if item:
                return _log_sale_and_respond(item, qty)

        if re.search(r'\b(selling\s*prices?|purchase\s*prices?|cost\s*prices?|available\s*stock|stock\s*available)\b', msg, re.IGNORECASE):
            return jsonify([{"type": "text", "content": _ai_text("Please send in one line: sold 3 melody, selling price 1, purchase price 0.25, stock 30.")}])

        sale_intent = re.search(r'\b(sold?|becha|sell|selling)\b', msg, re.IGNORECASE)
        analytics_query_like = bool(
            re.search(r'\b(yesterday|today|aaj|kal|tomorrow|next\s+day|this\s+week|last\s+week|last\s+month|previous\s+month|this\s+month|20\d\d)\b', msg) and
            re.search(r'\b(items?|products?|sales?|profit|revenue|report|summary|analysis|what|how|show|tell)\b', msg)
        )
        if sale_intent and not sale_match and not analytics_query_like:
            item_raw = re.sub(r'^.*?\b(?:sold?|becha|sell|selling)\b', '', msg, count=1, flags=re.IGNORECASE)
            item_raw = re.sub(r'[^a-zA-Z0-9\s]', ' ', item_raw)
            filler = {'now','please','today','just','kindly','bhaiya','na','re','yaar','man','hai','ka','ko'}
            words = [w for w in item_raw.split() if w.lower() not in filler]
            item = ' '.join(words).strip()

            # Fallback parser: handle cases like "sold 3 one litre milk packets"
            qty_prefixed_match = re.match(
                rf'^\s*({_SALE_QTY_VALUE_PATTERN})(?:\s*({_SALE_UNIT_PATTERN})\b)?\s+(.+)$',
                item,
                flags=re.IGNORECASE,
            )
            if qty_prefixed_match:
                parsed_qty = _parse_quantity_value(qty_prefixed_match.group(1))
                parsed_item = qty_prefixed_match.group(3).strip()
                if parsed_qty is not None and parsed_qty > 0 and parsed_item:
                    return _log_sale_and_respond(parsed_item, parsed_qty)

            if not item:
                return jsonify([{"type": "text", "content": _ai_text("Please tell item name and quantity. Example: sold 2 milk 1L.")}])

            known_product = None
            conn = None
            try:
                conn = sqlite3.connect('retail_bi.db')
                c = conn.cursor()
                row = _resolve_known_product_row(c, shop_id, item)
                known_product = row[0] if row else None
            except Exception:
                known_product = None
            finally:
                if conn is not None:
                    conn.close()

            if known_product:
                return jsonify([{"type": "text", "content": _ai_text(f"Please tell sold quantity for {known_product}. Example: sold 2 {known_product}.")}])

            session['pending_new_item'] = {
                'product_name': item,
                'quantity_sold': None,
                'price': None,
                'purchase_price': None,
                'initial_stock': None
            }
            pending_new_items[pending_key] = session['pending_new_item']
            unit = _get_stock_unit(item)
            unit_label = "kg" if unit == "kg" else "unit"
            return jsonify([{"type": "text", "content": _ai_text(f"'{item}' is a new item. Please share sold quantity in {unit}, selling price per {unit_label}, purchase price per {unit_label}, and stock in {unit}.")}])

        # ── INTENT 2: CHECK INVENTORY / STOCK ───────────────────────────────────
        if re.search(r'\b(stock|inventory|leftover|remaining|kitna\s+bacha|how\s+much|how\s+many|available)\b', msg):
            # Extract product phrase from common inventory question styles.
            specific = re.search(
                r'\bhow\s+(?:much|many)\s+([a-z0-9\s]{2,40})\s+(?:left(?:\s+over)?|remaining|available)\b',
                msg,
                re.IGNORECASE
            )
            if not specific:
                specific = re.search(
                    r'\b(?:stock|inventory)\s+(?:of|for)\s+([a-z0-9\s]{2,40})\b',
                    msg,
                    re.IGNORECASE
                )
            if not specific:
                specific = re.search(
                    r'\b([a-z0-9\s]{2,40})\s+(?:stock|inventory|left(?:\s+over)?|remaining|available)\b',
                    msg,
                    re.IGNORECASE
                )

            query = specific.group(1).strip() if specific else 'all'
            res = loop.run_until_complete(
                CheckInventoryTool('retail_bi.db').execute(v_user, CheckInventoryArgs(query=query))
            )
            return jsonify([{"type": "text", "content": _ai_text(res.result_for_llm)}])

        # ── INTENT 3: TODAY'S REPORT ─────────────────────────────────────────────
        if re.search(r'\b(today|aaj|abhi|this\s+morning|tonight)\b', msg) and \
           re.search(r'\b(sold|profit|revenue|items?|sales?|report|summary)\b', msg):
            include_g = not re.search(r'\b(no|dont|don\'t|without|skip)\s+(?:graph|chart)\b', msg)
            res = loop.run_until_complete(
                AnalyzeHistoricalTool('retail_bi.db').execute(v_user, AnalyzeHistoricalArgs(target_period=today_str, include_graph=include_g))
            )
            components = [{"type": "text", "content": _ai_text(res.result_for_llm)}]
            for fn in ["historical_graph.png"]:
                if os.path.exists(fn):
                    with open(fn, "rb") as f:
                        components.append({"type": "image", "content": base64.b64encode(f.read()).decode()})
                    os.remove(fn)
            return jsonify(components)

        # ── INTENT 3B: YESTERDAY'S REPORT ───────────────────────────────────────
        if re.search(r'\b(yesterday|kal)\b', msg) and \
           re.search(r'\b(sold|profit|revenue|items?|sales?|report|summary)\b', msg):
            include_g = not re.search(r'\b(no|dont|don\'t|without|skip)\s+(?:graph|chart)\b', msg)
            import datetime as dt
            yday = (dt.datetime.now() - dt.timedelta(days=1)).strftime('%Y-%m-%d')
            res = loop.run_until_complete(
                AnalyzeHistoricalTool('retail_bi.db').execute(v_user, AnalyzeHistoricalArgs(target_period=yday, include_graph=include_g))
            )
            components = [{"type": "text", "content": _ai_text(res.result_for_llm)}]
            for fn in ["historical_graph.png"]:
                if os.path.exists(fn):
                    with open(fn, "rb") as f:
                        components.append({"type": "image", "content": base64.b64encode(f.read()).decode()})
                    os.remove(fn)
            return jsonify(components)

        # ── INTENT 3BW: THIS WEEK / LAST WEEK REPORT ───────────────────────────
        weekly_intent = bool(re.search(r'\b(this\s+week|current\s+week|weekly|last\s+week|previous\s+week)\b', msg))
        weekly_metrics = bool(re.search(r'\b(sales?|profit|revenue|report|summary|analysis|graph|chart|explain)\b', msg))
        if weekly_intent and weekly_metrics:
            include_g = not re.search(r'\b(no|dont|don\'t|without|skip)\s+(?:graph|chart)\b', msg)
            import datetime as dt

            today_date = dt.datetime.now().date()
            this_monday = today_date - dt.timedelta(days=today_date.weekday())

            is_last_week = bool(re.search(r'\b(last\s+week|previous\s+week)\b', msg))
            if is_last_week:
                start_date = this_monday - dt.timedelta(days=7)
                end_date = this_monday - dt.timedelta(days=1)
                period_label = "Last Week"
            else:
                start_date = this_monday
                end_date = today_date
                period_label = "This Week"

            conn = None
            try:
                conn = sqlite3.connect('retail_bi.db')
                df_week = pd.read_sql(
                    """
                    SELECT date,
                           product_name,
                           SUM(revenue) AS revenue,
                           SUM(profit) AS profit
                    FROM sales_data
                    WHERE shop_id = ?
                      AND date >= ?
                      AND date <= ?
                    GROUP BY date, product_name
                    ORDER BY date ASC
                    """,
                    conn,
                    params=(shop_id, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d')),
                )

                if df_week.empty:
                    backend_text = (
                        f"No sales data found for {period_label.lower()} "
                        f"({start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')})."
                    )
                    return jsonify([{"type": "text", "content": _ai_text(backend_text)}])

                total_revenue = float(df_week['revenue'].sum())
                total_profit = float(df_week['profit'].sum())

                by_product = df_week.groupby('product_name')[['revenue', 'profit']].sum().sort_values('revenue', ascending=False)
                top_product = str(by_product.index[0])

                by_day = df_week.groupby('date')[['revenue', 'profit']].sum().sort_index()
                best_day = str(by_day['revenue'].idxmax())
                best_day_revenue = float(by_day.loc[best_day, 'revenue'])

                if include_g:
                    by_day_plot = by_day.copy()
                    by_day_plot.index = pd.to_datetime(by_day_plot.index)

                    plt.figure(figsize=(9, 4.5))
                    ax = plt.gca()
                    ax.set_facecolor('#0B0F19')
                    plt.gcf().patch.set_facecolor('#0B0F19')
                    ax.tick_params(colors='white')
                    for spine in ax.spines.values():
                        spine.set_edgecolor('#141928')

                    plt.plot(by_day_plot.index, by_day_plot['revenue'], label='Revenue', color='#00f0ff', linewidth=2)
                    plt.plot(by_day_plot.index, by_day_plot['profit'], label='Profit', color='#22c55e', linewidth=2)
                    plt.title(
                        f"{period_label} Sales and Profit ({start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')})",
                        color='white',
                        pad=14,
                    )
                    plt.xticks(rotation=35)
                    plt.legend(facecolor='#141928', edgecolor='#8e9bb0', labelcolor='white')
                    plt.tight_layout()
                    plt.savefig("historical_graph.png", dpi=100)
                    plt.close()

                backend_text = (
                    f"{period_label} ({start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}): "
                    f"Total sales ₹{_format_number(total_revenue)} and total profit ₹{_format_number(total_profit)}. "
                    f"Top item: {top_product}. Best sales day: {best_day} (₹{_format_number(best_day_revenue)}). "
                    f"{'Graph generated.' if include_g else 'Graph not requested.'}"
                )

                components = [{"type": "text", "content": _ai_text(backend_text)}]
                if include_g and os.path.exists("historical_graph.png"):
                    with open("historical_graph.png", "rb") as f:
                        components.append({"type": "image", "content": base64.b64encode(f.read()).decode()})
                    os.remove("historical_graph.png")
                return jsonify(components)
            except Exception as weekly_err:
                logger.error(f"Weekly report generation failed: {weekly_err}")
                return jsonify([{"type": "text", "content": _ai_text("Could not generate weekly report now. Please try again.")}])
            finally:
                if conn is not None:
                    conn.close()

        # ── INTENT 3C: TOMORROW FORECAST + REORDER ─────────────────────────────
        if re.search(r'\b(tomorrow|kal|next\s+day)\b', msg) and \
           re.search(r'\b(sale|sales|forecast|predict|reorder|restock|order)\b', msg):
            import datetime as dt
            tomorrow_date = (dt.datetime.now() + dt.timedelta(days=1)).date()

            forecast_line = "I could not compute tomorrow forecast right now."
            reorder_lines: List[str] = []
            conn = None
            try:
                conn = sqlite3.connect('retail_bi.db')

                # Real-time tomorrow estimate from recent daily demand and weekday pattern
                lookback_start = (pd.Timestamp.now() - pd.Timedelta(days=90)).strftime('%Y-%m-%d')
                df_daily = pd.read_sql(
                    """
                    SELECT date, SUM(revenue) AS revenue
                    FROM sales_data
                    WHERE shop_id = ? AND date >= ?
                    GROUP BY date
                    ORDER BY date ASC
                    """,
                    conn,
                    params=(shop_id, lookback_start)
                )

                if not df_daily.empty:
                    df_daily['date'] = pd.to_datetime(df_daily['date'])
                    today_floor = pd.Timestamp.now().normalize()
                    full_index = pd.date_range(df_daily['date'].min(), today_floor, freq='D')
                    daily_series = df_daily.set_index('date')['revenue'].astype(float).reindex(full_index, fill_value=0.0)

                    last7 = daily_series.tail(7)
                    last7_avg = float(last7.mean()) if len(last7) > 0 else 0.0

                    same_weekday = daily_series[daily_series.index.weekday == tomorrow_date.weekday()].tail(8)
                    weekday_avg = float(same_weekday.mean()) if len(same_weekday) > 0 else last7_avg

                    predicted = max(0.0, (0.65 * last7_avg) + (0.35 * weekday_avg))
                    recent_volatility = float(last7.std(ddof=0)) if len(last7) > 1 else 0.0
                    lower = max(0.0, predicted - recent_volatility)
                    upper = predicted + recent_volatility

                    forecast_line = (
                        f"Estimated sales for {tomorrow_date.strftime('%Y-%m-%d')}: "
                        f"₹{_format_number(predicted)} (likely range ₹{_format_number(lower)} to ₹{_format_number(upper)})."
                    )
                else:
                    forecast_line = (
                        f"Not enough recent daily sales data to estimate {tomorrow_date.strftime('%Y-%m-%d')} accurately."
                    )

                df_inv = pd.read_sql(
                    "SELECT product_name, total_stock, reorder_threshold FROM inventory WHERE shop_id = ? ORDER BY total_stock ASC",
                    conn,
                    params=(shop_id,)
                )

                for _, row in df_inv.iterrows():
                    stock_val = float(row['total_stock'])
                    threshold_val = float(row['reorder_threshold'])
                    if stock_val <= threshold_val:
                        insight = _build_reorder_insight(
                            conn=conn,
                            shop_id=shop_id,
                            product_name=str(row['product_name']),
                            current_stock=stock_val,
                            reorder_threshold=threshold_val,
                        )
                        if insight:
                            reorder_lines.append(insight)
            except Exception as reorder_err:
                logger.error(f"Tomorrow reorder guidance failed: {reorder_err}")
            finally:
                if conn is not None:
                    conn.close()

            reorder_block = "No immediate reorder alerts based on current safety thresholds."
            if reorder_lines:
                reorder_block = "\n".join(f"• {line}" for line in reorder_lines[:5])

            combined_text = (
                f"Tomorrow Sales Outlook:\n{forecast_line}\n\n"
                f"Reorder Guidance:\n{reorder_block}"
            )

            components = [{"type": "text", "content": _ai_text(combined_text)}]
            for fn in ["historical_graph.png"]:
                if os.path.exists(fn):
                    with open(fn, "rb") as f:
                        components.append({"type": "image", "content": base64.b64encode(f.read()).decode()})
                    os.remove(fn)
            return jsonify(components)

        # ── INTENT 3D: REORDER ALERTS ───────────────────────────────────────────
        if re.search(r'\b(reorder|restock|order)\b', msg) and \
           re.search(r'\b(alert|alerts|need|required|requireds|what|which|items?|products?)\b', msg):
            conn = None
            try:
                conn = sqlite3.connect('retail_bi.db')
                df_inv = pd.read_sql(
                    "SELECT product_name, total_stock, reorder_threshold FROM inventory WHERE shop_id = ? ORDER BY total_stock ASC",
                    conn,
                    params=(shop_id,)
                )

                reorder_lines: List[str] = []
                for _, row in df_inv.iterrows():
                    stock_val = float(row['total_stock'])
                    threshold_val = float(row['reorder_threshold'])
                    if stock_val <= threshold_val:
                        insight = _build_reorder_insight(
                            conn=conn,
                            shop_id=shop_id,
                            product_name=str(row['product_name']),
                            current_stock=stock_val,
                            reorder_threshold=threshold_val,
                        )
                        if insight:
                            reorder_lines.append(insight)

                if reorder_lines:
                    backend_text = "Reorder Alerts:\n" + "\n".join(f"• {line}" for line in reorder_lines[:8])
                else:
                    backend_text = "No immediate reorder alerts. Current stock is above reorder thresholds for all items."

                return jsonify([{"type": "text", "content": _ai_text(backend_text)}])
            except Exception as reorder_only_err:
                logger.error(f"Reorder-only intent failed: {reorder_only_err}")
                return jsonify([{"type": "text", "content": _ai_text("I could not fetch reorder alerts right now. Please try again.")}])
            finally:
                if conn is not None:
                    conn.close()

        # ── INTENT 4: HISTORICAL DATE ANALYSIS ───────────────────────────────────
        date_match = re.search(r'(20\d\d[-/]\d{1,2}(?:[-/]\d{1,2})?|\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b[\s\d]*20\d\d)', msg, re.IGNORECASE)
        if date_match and re.search(r'\b(profit|revenue|sales?|report|analysis|performance|items?|sold)\b', msg):
            period = date_match.group(1).replace('/', '-').strip()
            include_g = not re.search(r'\b(no|dont|don\'t|without|skip)\s+(?:graph|chart)\b', msg)
            res = loop.run_until_complete(
                AnalyzeHistoricalTool('retail_bi.db').execute(v_user, AnalyzeHistoricalArgs(target_period=period, include_graph=include_g))
            )
            components = [{"type": "text", "content": _ai_text(res.result_for_llm)}]
            for fn in ["historical_graph.png"]:
                if os.path.exists(fn):
                    with open(fn, "rb") as f:
                        components.append({"type": "image", "content": base64.b64encode(f.read()).decode()})
                    os.remove(fn)
            return jsonify(components)

        # ── INTENT 5: LAST MONTH / LAST WEEK SHORTCUTS ───────────────────────────
        if re.search(r'\b(last\s+month|pichle\s+mahine|previous\s+month)\b', msg):
            import datetime as dt
            last = (dt.datetime.now().replace(day=1) - dt.timedelta(days=1))
            period = last.strftime('%Y-%m')
            res = loop.run_until_complete(
                AnalyzeHistoricalTool('retail_bi.db').execute(v_user, AnalyzeHistoricalArgs(target_period=period, include_graph=True))
            )
            components = [{"type": "text", "content": _ai_text(res.result_for_llm)}]
            for fn in ["historical_graph.png"]:
                if os.path.exists(fn):
                    with open(fn, "rb") as f:
                        components.append({"type": "image", "content": base64.b64encode(f.read()).decode()})
                    os.remove(fn)
            return jsonify(components)

        # ── INTENT 6: FORECAST ────────────────────────────────────────────────────
        if re.search(r'\b(forecast|predict|future|next\s+month|agle\s+mahine|coming\s+months?)\b', msg):
            res = loop.run_until_complete(
                SarimaForecastTool('retail_bi.db').execute(v_user, ForecastArgs(query='sales'))
            )
            components = [{"type": "text", "content": _ai_text(res.result_for_llm)}]
            for fn in ["forecast_graph.png"]:
                if os.path.exists(fn):
                    with open(fn, "rb") as f:
                        components.append({"type": "image", "content": base64.b64encode(f.read()).decode()})
                    os.remove(fn)
            return jsonify(components)

        # ── FALLBACK: Send to Vanna AI agent for other queries ───────────────────
        async def fetch_from_agent():
            components = []
            async for comp in agent.send_message(v_user, f"Today is {today_str}. {user_message}"):
                rich = getattr(comp, 'rich_component', None)
                df_comp = getattr(comp, 'dataframe_component', None)
                img_comp = getattr(comp, 'image_component', None)

                if rich and hasattr(rich, 'content') and rich.content:
                    # Strip any echoed context markers
                    out = re.sub(r'\[TODAY\'S DATE:[^\]]*\]', '', rich.content)
                    out = re.sub(r'\[SHOP CATALOG[^\]]*\]', '', out)
                    out = re.sub(r'\[INSTRUCTION:[^\]]*\]', '', out)
                    out = out.replace("Running tool:", "").replace("Query:", "").strip()

                    # If model emits JSON tool calls as text, execute them instead of showing raw JSON.
                    tool_json = None
                    if '"name"' in out and '"parameters"' in out:
                        try:
                            candidate = out
                            if not candidate.lstrip().startswith('{'):
                                start = candidate.find('{')
                                end = candidate.rfind('}') + 1
                                candidate = candidate[start:end]
                            tool_json = json.loads(candidate)
                        except Exception:
                            tool_json = None

                    if isinstance(tool_json, dict):
                        name = tool_json.get("name")
                        params = tool_json.get("parameters", {})
                        if not isinstance(params, dict):
                            params = {}

                        tool_res = None
                        try:
                            if name == "log_sale":
                                tool_res = await LogSaleTool('retail_bi.db').execute(v_user, LogSaleArgs(**params))
                            elif name == "analyze_historical_sales":
                                tool_res = await AnalyzeHistoricalTool('retail_bi.db').execute(v_user, AnalyzeHistoricalArgs(**params))
                            elif name == "check_inventory":
                                tool_res = await CheckInventoryTool('retail_bi.db').execute(v_user, CheckInventoryArgs(**params))
                            elif name == "forecast_sales":
                                tool_res = await SarimaForecastTool('retail_bi.db').execute(v_user, ForecastArgs(**params))
                        except Exception as tool_err:
                            logger.error(f"Tool-call JSON execution failed: {tool_err}")
                            tool_res = None

                        if tool_res is not None:
                            components.append({"type": "text", "content": _ai_text(tool_res.result_for_llm)})
                            for img_fn in ["forecast_graph.png", "historical_graph.png"]:
                                if os.path.exists(img_fn):
                                    with open(img_fn, "rb") as f:
                                        components.append({"type": "image", "content": base64.b64encode(f.read()).decode()})
                                    os.remove(img_fn)
                            continue

                    if out:
                        components.append({"type": "text", "content": _ai_text(out)})
                elif df_comp and hasattr(df_comp, 'dataframe') and df_comp.dataframe is not None:
                    components.append({"type": "dataframe", "content": df_comp.dataframe.to_html(classes="data-table", index=False)})
                elif img_comp and hasattr(img_comp, 'image_bytes') and img_comp.image_bytes:
                    components.append({"type": "image", "content": base64.b64encode(img_comp.image_bytes).decode()})

            for fn in ["forecast_graph.png", "historical_graph.png"]:
                if os.path.exists(fn):
                    with open(fn, "rb") as f:
                        components.append({"type": "image", "content": base64.b64encode(f.read()).decode()})
                    os.remove(fn)
            return components

        try:
            results = loop.run_until_complete(fetch_from_agent())
        except Exception as e:
            logger.error(f"Agent error: {e}")
            results = [{"type": "text", "content": _ai_text("Bhaiya, something went wrong. Please try again!")}]

        return jsonify(results)

    app.run(host="0.0.0.0", port=5000)

if __name__ == "__main__":
    run_retail_bi_web()
