#!/usr/bin/env python
"""
Test script to debug the portfolio optimization workflow.
"""
import json
import portfolio  # Import your modified portfolio module
import pandas as pd

def test_portfolio():
    print("Loading input data...")
    try:
        with open("input.json", "r") as f:
            data = json.load(f)
            input_data = data["data"]
            
        # Set evaluation date for testing - ensure it's a string
        input_data["evaluation_date"] = input_data["from"]
        print(f"Using evaluation_date: {input_data['evaluation_date']}")
        
        print("Running portfolio optimization...")
        result = portfolio.run(input_data)
        
        print("\nResults:")
        print(f"Selected {len(result['selected_assets_weights'])} assets")
        if result["selected_assets_weights"]:
            print("\nSelected assets and their weights:")
            for asset, weight in result["selected_assets_weights"].items():
                print(f"{asset}: {weight:.4f}")
        else:
            print("No assets were selected. Check the warnings.")
        
        # Additional debugging info
        print("\nChecking data structure:")
        assets = input_data["assets"]
        sample_asset = next(iter(assets.values()))
        print(f"Sample dates: {list(sample_asset['history'].keys())[:5]}")
        
        # Check if dates can be parsed correctly
        print("\nTesting date parsing:")
        dates = list(sample_asset['history'].keys())[:5]
        for date in dates:
            try:
                parsed = pd.to_datetime(date)
                print(f"  {date} -> {parsed}")
            except Exception as e:
                print(f"  Error parsing {date}: {e}")
        
        return result
    except Exception as e:
        print(f"Error during execution: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    test_portfolio()