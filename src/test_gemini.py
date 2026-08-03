"""
test_gemini.py
---------------
Standalone connectivity test for the Gemini API — a raw HTTP call, bypassing
Streamlit, LangChain, and any SDK. This isolates whether the problem is:
  - your API key (clear 401/403 error)
  - your quota (clear 429 error)
  - your NETWORK silently blocking Google's API domain (hangs / times out)

Run directly:
    python test_gemini.py
"""

import os
import sys
import time

import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("ERROR: GOOGLE_API_KEY not found in .env — check that file first.")
    sys.exit(1)

print(f"Using API key starting with: {api_key[:8]}...")
print("Sending a raw HTTPS request to generativelanguage.googleapis.com")
print("(will wait up to 20 seconds, then report a clear timeout if it hangs)\n")

url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
payload = {"contents": [{"parts": [{"text": "Say hello in one short sentence."}]}]}

start = time.time()
try:
    resp = requests.post(url, headers=headers, json=payload, timeout=20)
    elapsed = time.time() - start
    print(f"Got a response in {elapsed:.1f}s — HTTP status: {resp.status_code}")
    print("Response body:")
    print(resp.text[:1000])
except requests.exceptions.Timeout:
    elapsed = time.time() - start
    print(f"TIMED OUT after {elapsed:.1f}s with no response at all.")
    print("This points to your network/firewall silently blocking or dropping")
    print("connections to generativelanguage.googleapis.com — not a quota or")
    print("key problem. Try a mobile hotspot to confirm.")
except requests.exceptions.ConnectionError as e:
    elapsed = time.time() - start
    print(f"CONNECTION ERROR after {elapsed:.1f}s: {e}")
    print("This usually means DNS or the network is actively refusing the connection.")
except Exception as e:
    elapsed = time.time() - start
    print(f"UNEXPECTED ERROR after {elapsed:.1f}s: {type(e).__name__}: {e}")
