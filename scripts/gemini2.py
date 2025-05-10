import json
import copy
import pandas as pd
import random
import os # For file operations if needed

# --- Mock Portfolio Optimizer ---
# This class would normally contain your quantum algorithm (QAE).
# For now, it randomly assigns weights to the given assets.
class PortfolioOptimizer:
    def run(self, portfolio_input_data):
        """
        Simulates the portfolio optimization.
        Input:
            portfolio_input_data (dict): Contains 'assets' (selected stocks with their info and history)
                                         and 'num_assets' (number of selected assets).
        Output:
            dict: {'selected_assets_weights': {'TICKER1': w1, 'TICKER2': w2, ...}}
        """
        selected_assets_info = portfolio_input_data.get('assets', {})
        selected_tickers = list(selected_assets_info.keys())

        if not selected_tickers:
            return {'selected_assets_weights': {}}

        num_selected_assets = len(selected_tickers)

        # Assign random weights that sum to 1
        rand_weights = [random.random() for _ in range(num_selected_assets)]
        sum_rand_weights = sum(rand_weights)

        if sum_rand_weights == 0: # Highly unlikely with random.random()
            if num_selected_assets > 0:
                normalized_weights = [1.0 / num_selected_assets] * num_selected_assets
            else:
                normalized_weights = []
        else:
            normalized_weights = [w / sum_rand_weights for w in rand_weights]

        weights_dict = {ticker: weight for ticker, weight in zip(selected_tickers, normalized_weights)}

        return {'selected_assets_weights': weights_dict}

# Instantiate the optimizer. In a real scenario, this would be your QAE module/instance.
portfolio_optimizer_instance = PortfolioOptimizer()

# --- Main Simulation Logic ---
def run_simulation(input_data, solver_params, extra_arguments, num_stocks_to_select=50):
    """
    Runs the portfolio simulation.
    input_data: dict, the 'data' field from your JSON.
    solver_params: dict, placeholder for solver parameters.
    extra_arguments: dict, placeholder for extra arguments.
    num_stocks_to_select: int, the number of stocks to select for the portfolio.
    """
    from_str = input_data['from']
    to_str = input_data['to']
    all_assets_data = input_data.get('assets', {})

    if not all_assets_data:
        print("Error: 'assets' field is missing or empty in the input data.")
        return {"results": {}, "final_result": 1.0, "error": "Missing or empty 'assets' data."}

    dfs = []
    for asset_ticker, asset_info in all_assets_data.items():
        if 'history' in asset_info and isinstance(asset_info['history'], dict) and asset_info['history']:
            try:
                processed_history = {k: float(v) for k, v in asset_info['history'].items()}
                history_series = pd.Series(processed_history, name=asset_ticker)
                dfs.append(history_series)
            except (ValueError, TypeError) as e:
                print(f"Warning: Non-numeric or invalid price data for {asset_ticker}. Skipping. Error: {e}")
        # else:
            # print(f"Info: Asset {asset_ticker} has no/empty history or invalid format. Skipping.")
            pass

    if not dfs:
        print("Error: No assets with valid historical data found to build price DataFrame.")
        return {"results": {}, "final_result": 1.0, "error": "No assets with valid history."}

    df_prices = pd.concat(dfs, axis=1)
    df_prices.index = pd.to_datetime(df_prices.index)
    df_prices = df_prices.sort_index()

    df_returns = df_prices.ffill().bfill().pct_change()
    df_returns.index = pd.to_datetime(df_returns.index)

    ini = 1.0
    # results will store {'date_str': {'portfolio_value': value, 'asset_weights': {ticker: weight, ...}}}
    results_over_time = {}

    try:
        from_date = pd.to_datetime(from_str)
        to_date = pd.to_datetime(to_str)
    except Exception as e:
        print(f"Error: Invalid 'from' or 'to' date format: {e}")
        return {"results": {}, "final_result": 1.0, "error": "Invalid date format."}

    simulation_dates = sorted([
        date for date in df_returns.index
        if date >= from_date and date <= to_date and not pd.isna(date)
    ])

    if not simulation_dates:
        print(f"Warning: No simulation dates found between {from_date.strftime('%Y-%m-%d')} and {to_date.strftime('%Y-%m-%d')} in the processed data.")
        conceptual_initial_date = (from_date - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        results_over_time[conceptual_initial_date] = {'portfolio_value': ini, 'asset_weights': {}}
        return {"results": results_over_time, "final_result": ini, "info": "No valid simulation period found in data."}

    first_simulation_date = simulation_dates[0]
    initial_value_date_key = (first_simulation_date - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    results_over_time[initial_value_date_key] = {'portfolio_value': ini, 'asset_weights': {}} # No weights before first decision

    for t_dt in simulation_dates:
        t_str_for_input = t_dt.strftime('%Y-%m-%d')
        current_assets_for_decision = {}

        for asset_ticker, asset_full_info in all_assets_data.items():
            if 'history' not in asset_full_info or not isinstance(asset_full_info['history'], dict) or not asset_full_info['history']:
                continue
            history_before_t = {}
            for date_str, price in asset_full_info['history'].items():
                try:
                    if pd.to_datetime(date_str) < t_dt: # History strictly before current evaluation time
                        history_before_t[date_str] = float(price)
                except (ValueError, TypeError):
                    pass
            if history_before_t:
                asset_copy = copy.deepcopy(asset_full_info)
                asset_copy['history'] = history_before_t
                current_assets_for_decision[asset_ticker] = asset_copy

        selected_weights = {} # Default to empty weights if no selection/optimization happens
        gain = 0.0

        if current_assets_for_decision:
            available_tickers = list(current_assets_for_decision.keys())
            num_to_select_this_period = min(num_stocks_to_select, len(available_tickers))

            if num_to_select_this_period > 0:
                selected_tickers_for_portfolio = random.sample(available_tickers, num_to_select_this_period)
                portfolio_feed_assets = {
                    ticker: current_assets_for_decision[ticker] for ticker in selected_tickers_for_portfolio
                }
                portfolio_input_dict = {
                    'num_assets': len(selected_tickers_for_portfolio),
                    'assets': portfolio_feed_assets,
                    'evaluation_date': t_str_for_input
                }
                portfolio_run_output = portfolio_optimizer_instance.run(portfolio_input_dict)
                selected_weights = portfolio_run_output['selected_assets_weights']

                if t_dt in df_returns.index:
                    for asset_ticker, weight in selected_weights.items():
                        if asset_ticker in df_returns.columns and not pd.isna(df_returns.loc[t_dt, asset_ticker]):
                            gain += (df_returns.loc[t_dt, asset_ticker] * weight)
        # else:
            # print(f"Info: No assets with history before {t_str_for_input} to make decisions. Holding cash.")


        ini = ini * (1.0 + gain)
        results_over_time[t_dt.strftime('%Y-%m-%d')] = {
            'portfolio_value': ini,
            'asset_weights': selected_weights # Store the weights used for this day's gain
        }

    final_res_dict = {
        'results': results_over_time,
        'final_result': ini
    }
    return final_res_dict

# --- Helper to load JSON ---
def load_json_data(filepath):
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        return data
    except FileNotFoundError:
        print(f"Error: The file {filepath} was not found.")
        return None
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from the file {filepath}.")
        return None
    except Exception as e:
        print(f"An unexpected error occurred while loading {filepath}: {e}")
        return None

# --- Main execution block ---
if __name__ == "__main__":
    dummy_json_data_content = {
        "data": {
            "from": "2022-05-11", # Start date for simulation
            "to": "2022-05-13",   # End date for simulation
            "num_assets": 4,
            "assets": {
                "AAL": {
                    "environmentScore": 9.55, "socialScore": 11.32, "governanceScore": 2.94,
                    "currency": "USD", "marketCap": 6.8e9, "country": "United States",
                    "history": { # Prices up to 2022-05-16 to allow returns calculation for 05-13
                        "2022-05-09": 16.32, "2022-05-10": 16.57, "2022-05-11": 15.97,
                        "2022-05-12": 15.49, "2022-05-13": 16.58, "2022-05-16": 16.55
                    }
                },
                "XYZ": {
                    "environmentScore": None, "socialScore": None, "governanceScore": None,
                    "currency": "USD", "marketCap": 1.0e9,
                    "history": {
                        "2022-05-09": 100.0, "2022-05-10": 101.0, "2022-05-11": 102.0,
                        "2022-05-12": 100.0, "2022-05-13": 103.0, "2022-05-16": 104.0
                    }
                },
                 "BROKEN": { # This stock will be skipped due to bad price data
                    "history": {"2022-05-09": "not-a-number", "2022-05-10": 101.0}
                },
                "NOHIST": {"currency": "USD"},
                "EMPTYHIST":{"history": {}}
            }
        }
    }
    dummy_filepath = "dummy_stock_data.json"
    try:
        with open(dummy_filepath, 'w') as f:
            json.dump(dummy_json_data_content, f, indent=4)
        print(f"Generated dummy data file: {dummy_filepath}")
    except IOError as e:
        print(f"Error writing dummy file: {e}")
        exit()

    print("\nAttempting to run simulation with dummy data...")

    json_file_to_process = dummy_filepath
    # json_file_to_process = "path/to/your/large_stock_data.json" # Replace with your actual file

    raw_data = load_json_data(json_file_to_process)

    if raw_data and 'data' in raw_data:
        input_data_for_run = raw_data['data']
        solver_parameters = {}
        extra_args = {}

        # For dummy data, select 1 or 2 stocks. For your large file, use 50.
        num_available_for_selection = len([
            a for a, info in input_data_for_run.get('assets', {}).items()
            if 'history' in info and info['history'] and not any(isinstance(p, str) for p in info['history'].values()) # Basic check for valid history
        ])
        num_selected = min(2, num_available_for_selection) if num_available_for_selection > 0 else 0
        # For your actual run, you'd set this to 50:
        # num_selected = 50


        results_summary = run_simulation(
            input_data_for_run,
            solver_parameters,
            extra_args,
            num_stocks_to_select=num_selected
        )

        print("\n--- Simulation Results ---")
        if "error" in results_summary:
            print(f"Error during simulation: {results_summary['error']}")
        if "info" in results_summary:
            print(f"Info: {results_summary['info']}")

        if results_summary.get('results'):
            # Sort results by date for printing
            sorted_results_items = sorted(results_summary['results'].items(), key=lambda item: pd.to_datetime(item[0]))

            for date_str, data_for_day in sorted_results_items:
                print(f"\nDate: {date_str}")
                print(f"  Portfolio Value: {data_for_day['portfolio_value']:.6f}")
                if data_for_day['asset_weights']:
                    print("  Asset Allocations (Weights):")
                    for stock, weight in data_for_day['asset_weights'].items():
                        print(f"    {stock}: {weight*100:.2f}%")
                else:
                    if date_str != (pd.to_datetime(input_data_for_run['from']) - pd.Timedelta(days=1)).strftime('%Y-%m-%d'):
                         print("  Asset Allocations (Weights): No assets selected or held for this period.")


        final_val = results_summary.get('final_result')
        if final_val is not None:
             print(f"\nFinal portfolio value: {final_val:.6f}")
        else:
            print("\nFinal portfolio value: N/A")
    else:
        print("Failed to load or parse data for simulation.")

    # try:
    #     if os.path.exists(dummy_filepath):
    #         os.remove(dummy_filepath)
    #         print(f"\nCleaned up dummy file: {dummy_filepath}")
    # except OSError as e:
    #     print(f"Error removing dummy file: {e}")