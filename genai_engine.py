import os
import pandas as pd
import logging
import requests
import json
import re
from typing import Dict, Any, Optional

logger = logging.getLogger("GenAIEngine")

class GenAIEngine:
    def __init__(self):
        # Default Ollama local URL
        self.ollama_url = "http://localhost:11434/api/generate"
        self.default_model = os.getenv("OLLAMA_MODEL", "llama3.1")
        logger.info("GenAI Engine initialized for local Ollama (Llama 3.1).")

    def _generate_text(
        self,
        prompt: str,
        timeout: int = 120,
        model: Optional[str] = None,
        temperature: float = 0.0,
    ) -> str:
        payload = {
            "model": model or self.default_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        response = requests.post(self.ollama_url, json=payload, timeout=timeout)
        if response.status_code == 200:
            return response.json().get("response", "").strip()
        raise RuntimeError(f"Ollama returned status {response.status_code}")

    def process_forecast(self, forecast_series: pd.Series, metrics: Dict[str, float]) -> str:
        """
        Analyzes the SARIMA forecast and pumps the metrics into the local Ollama
        to synthesize authentic organic business recommendations.
        """
        try:
            start_val = forecast_series.iloc[0]
            end_val = forecast_series.iloc[-1]
            start_val = start_val if start_val > 0 else 1e-5
            growth_rate = ((end_val - start_val) / start_val) * 100
            
            trend = "stable"
            if growth_rate > 5: trend = "increasing positively"
            elif growth_rate < -5: trend = "decreasing negatively"
                
            peak_month_idx = forecast_series.argmax()
            peak_month = forecast_series.index[peak_month_idx].strftime('%B %Y')
            
            low_month_idx = forecast_series.argmin()
            low_month = forecast_series.index[low_month_idx].strftime('%B %Y')

            system_prompt = (
                "You are a very friendly, helpful assistant for a local Kirana (small grocery) shop owner in India. "
                "I have calculated the future sales predictions using some math. "
                f"The sales are {trend} and will grow by {growth_rate:.1f}%. "
                f"The highest sales will happen in {peak_month}, and the lowest sales will be in {low_month}. "
                "Write a very simple, warm, and friendly message to the shop owner explaining this. "
                "Use simple daily English. No complex business words. "
                "Give them exactly 3 simple pieces of advice on what they should order next for their shop."
            )

            response_text = self._generate_text(system_prompt, timeout=120, temperature=0.2)
            return response_text or "Ollama returned an empty response."

        except Exception as e:
            logger.error(f"GenAI processing failure: {e}")
            return f"Warning: Could not contact local Llama 3.1. Please ensure Ollama is running. Error: {str(e)}"

    def rewrite_response(self, backend_text: str, user_message: str = "") -> str:
        """
        Rewrites deterministic backend output into a natural, AI-style response
        without changing factual values.
        """
        if not backend_text:
            return backend_text

        prompt = (
            "You are SmartRetail AI. Rewrite ONLY the backend message in very simple daily English. "
            "Use short words and short lines that any shop worker can understand. "
            "Keep it concise (1-3 short sentences). "
            "No technical words. No complex grammar. "
            "DO NOT change facts, numbers, prices, quantities, item names, stock counts, dates, or warnings. "
            "DO NOT invent any extra data. "
            "DO NOT include any information that is not explicitly present in the backend message. "
            f"Backend message: {backend_text}\n"
            "Final response:"
        )

        try:
            rewritten = self._generate_text(prompt, timeout=60, temperature=0.15)
            if not rewritten:
                return backend_text

            cleaned = rewritten.strip()
            cleaned = re.sub(r'^Here is the rewritten backend message:\s*', '', cleaned, flags=re.IGNORECASE)
            cleaned = cleaned.strip().strip('"').strip()

            backend_nums = re.findall(r'\d+(?:\.\d+)?', backend_text)
            rewritten_nums = re.findall(r'\d+(?:\.\d+)?', cleaned)
            if sorted(backend_nums) != sorted(rewritten_nums):
                return backend_text

            if ('₹' not in backend_text and '$' not in backend_text) and ('₹' in cleaned or '$' in cleaned):
                return backend_text

            quoted_entities = re.findall(r"'([^']+)'", backend_text)
            rewritten_quoted = re.findall(r"'([^']+)'", cleaned)
            if not quoted_entities and rewritten_quoted:
                return backend_text
            for entity in quoted_entities:
                if entity and entity.lower() not in cleaned.lower():
                    return backend_text

            return cleaned if cleaned else backend_text
        except Exception as e:
            logger.warning(f"AI rewrite fallback to backend text due to error: {e}")
            return backend_text
