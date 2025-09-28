import plotext as plt
import matplotlib.pyplot as mplt
import matplotlib.dates as mdates
from datetime import datetime
import pandas as pd


def save_chart_with_matplotlib(dates, prices, highs=None, lows=None, save_path="btc_price_chart.png"):
    """
    Save BTC price chart using matplotlib for high-quality image output (last 5 weeks).
    
    Args:
        dates (list): List of datetime objects (filtered to last 35 days)
        prices (list): List of close prices
        highs (list, optional): List of high prices
        lows (list, optional): List of low prices  
        save_path (str): Path where to save the image
    """
    # Create matplotlib figure with extra height for price labels
    fig, ax = mplt.subplots(figsize=(16, 12))
    
    # Plot the data with better styling for daily data
    ax.plot(dates, prices, marker='o', linewidth=2, markersize=2, label='Close Price', color='#1f77b4', alpha=0.8)
    
    # Add price labels to every close price point
    for i, (date, price) in enumerate(zip(dates, prices)):
        # Only show every few labels if too many points to avoid overcrowding
        if len(dates) <= 45:  # For 30-day view, show all prices
            ax.annotate(f'${price:,.0f}', 
                       (date, price), 
                       textcoords="offset points", 
                       xytext=(0,10), 
                       ha='center', 
                       fontsize=7, 
                       color='#1f77b4',
                       alpha=0.8)
        elif i % max(1, len(dates) // 15) == 0:  # Show every nth point for longer periods
            ax.annotate(f'${price:,.0f}', 
                       (date, price), 
                       textcoords="offset points", 
                       xytext=(0,10), 
                       ha='center', 
                       fontsize=7, 
                       color='#1f77b4',
                       alpha=0.8)
    
    if highs and len(highs) == len(dates):
        ax.plot(dates, highs, linewidth=1.5, label='High', color='#2ca02c', alpha=0.7)
    
    if lows and len(lows) == len(dates):
        ax.plot(dates, lows, linewidth=1.5, label='Low', color='#d62728', alpha=0.7)
    
    # Customize the plot for daily timeseries
    days_shown = len(dates)
    if days_shown >= 180:
        title = f'Bitcoin (BTC) Price - Last {days_shown} Days (6 Months) - 5 years historical'
    elif days_shown >= 90:
        title = f'Bitcoin (BTC) Price - Last {days_shown} Days (3 Months) - 5 years historical'
    elif days_shown >= 35:
        title = f'Bitcoin (BTC) Price - Last {days_shown} Days ({days_shown//7} Weeks) - 5 years historical'
    else:
        title = f'Bitcoin (BTC) Price - {days_shown} Days (5 years historical)'
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Price (USD)', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    # Format x-axis based on data length
    if len(dates) <= 45:  # For 30-day + prediction view, show all days
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
        mplt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    elif len(dates) > 120:
        # For 6+ months: Show bi-weekly intervals
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
    elif len(dates) > 60:
        # For 3-6 months: Show weekly intervals
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
    else:
        # For 1-3 months: Show every few days
        interval = max(2, len(dates) // 15)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=interval))
    
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
    ax.xaxis.set_minor_locator(mdates.DayLocator(interval=1))
    mplt.xticks(rotation=45)
    
    # Add statistics text
    if prices:
        min_price = min(prices)
        max_price = max(prices)
        current_price = prices[-1]
        stats_text = f'Min: ${min_price:,.0f} | Max: ${max_price:,.0f} | Latest: ${current_price:,.0f}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=11, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8, pad=0.5))
    
    # Adjust layout and save with better margins
    mplt.tight_layout(pad=2.0)
    mplt.subplots_adjust(left=0.08, right=0.95, top=0.92, bottom=0.15)
    mplt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    mplt.close()  # Close the figure to free memory
    
    print(f"📁 High-quality chart saved to: {save_path}")


def save_chart_with_matplotlib_extended(dates, prices, highs=None, lows=None, pred_dates=None, pred_prices=None, save_path="btc_price_chart.png", days_shown=180):
    """
    Save BTC price chart with optional prediction data using matplotlib.
    
    Args:
        dates (list): List of datetime objects for historical data
        prices (list): List of close prices for historical data
        highs (list, optional): List of high prices
        lows (list, optional): List of low prices  
        pred_dates (list, optional): List of datetime objects for prediction data
        pred_prices (list, optional): List of predicted close prices
        save_path (str): Path where to save the image
    """
    # Create matplotlib figure with extra height for price labels
    fig, ax = mplt.subplots(figsize=(16, 12))
    
    # Plot historical data
    ax.plot(dates, prices, marker='o', linewidth=2, markersize=2, label='Historical Close Price', color='#1f77b4', alpha=0.8)
    
    # Add price labels to historical points
    for i, (date, price) in enumerate(zip(dates, prices)):
        if len(dates) <= 45:  # For 30-day view, show all prices
            ax.annotate(f'${price:,.0f}', 
                       (date, price), 
                       textcoords="offset points", 
                       xytext=(0,10), 
                       ha='center', 
                       fontsize=7, 
                       color='#1f77b4',
                       alpha=0.8)
        elif i % max(1, len(dates) // 15) == 0:  # Show every nth point for longer periods
            ax.annotate(f'${price:,.0f}', 
                       (date, price), 
                       textcoords="offset points", 
                       xytext=(0,10), 
                       ha='center', 
                       fontsize=7, 
                       color='#1f77b4',
                       alpha=0.8)
    
    if highs and len(highs) == len(dates):
        ax.plot(dates, highs, linewidth=1.5, label='High', color='#2ca02c', alpha=0.7)
    
    if lows and len(lows) == len(dates):
        ax.plot(dates, lows, linewidth=1.5, label='Low', color='#d62728', alpha=0.7)
    
    # Plot prediction data if available - connect with last historical point
    if pred_dates and pred_prices and len(pred_dates) == len(pred_prices):
        # Create connected prediction line starting from last historical point
        connected_dates = [dates[-1]] + pred_dates
        connected_prices = [prices[-1]] + pred_prices
        ax.plot(connected_dates, connected_prices, marker='s', linewidth=2, markersize=4, 
                label='Prediction', color='#ff7f0e', alpha=0.8, linestyle='--')
        
        # Add price labels to prediction points
        for i, (date, price) in enumerate(zip(pred_dates, pred_prices)):
            if len(pred_dates) <= 20:  # Show all prediction prices for short forecasts
                ax.annotate(f'${price:,.0f}', 
                           (date, price), 
                           textcoords="offset points", 
                           xytext=(0,10), 
                           ha='center', 
                           fontsize=7, 
                           color='#ff7f0e',
                           alpha=0.9,
                           weight='bold')  # Bold for predictions
            elif i % 3 == 0:  # Show every 3rd prediction point for longer forecasts
                ax.annotate(f'${price:,.0f}', 
                           (date, price), 
                           textcoords="offset points", 
                           xytext=(0,10), 
                           ha='center', 
                           fontsize=7, 
                           color='#ff7f0e',
                           alpha=0.9,
                           weight='bold')
    
    # Combine all dates for title and formatting
    all_dates = dates + (pred_dates if pred_dates else [])
    days_shown = len(dates)
    pred_days = len(pred_dates) if pred_dates else 0
    
    # Customize the plot
    if pred_days > 0:
        if days_shown == 30:
            title = f'Bitcoin (BTC) Price - 30 Days + {pred_days} Day Forecast (5 years historical)'
        else:
            title = f'Bitcoin (BTC) Price - {days_shown} Historical + {pred_days} Predicted Days (5 years historical)'
    else:
        if days_shown == 30:
            title = f'Bitcoin (BTC) Price - Last 30 Days (5 years historical)'
        elif days_shown >= 180:
            title = f'Bitcoin (BTC) Price - Last {days_shown} Days (6 Months) - 5 years historical'
        elif days_shown >= 90:
            title = f'Bitcoin (BTC) Price - Last {days_shown} Days (3 Months) - 5 years historical'
        elif days_shown >= 35:
            title = f'Bitcoin (BTC) Price - Last {days_shown} Days ({days_shown//7} Weeks) - 5 years historical'
        else:
            title = f'Bitcoin (BTC) Price - {days_shown} Days (5 years historical)'
    
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Price (USD)', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    # Format x-axis based on total data length
    total_length = len(all_dates)
    if total_length <= 45:  # For 30-day + prediction view, show all days
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
        mplt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    elif total_length > 120:
        # For 6+ months: Show bi-weekly intervals
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
    elif total_length > 60:
        # For 3-6 months: Show weekly intervals
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
    else:
        # For 1-3 months: Show every few days
        interval = max(2, total_length // 15)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=interval))
    
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
    ax.xaxis.set_minor_locator(mdates.DayLocator(interval=1))
    mplt.xticks(rotation=45)
    
    # Add statistics text
    all_prices = prices + (pred_prices if pred_prices else [])
    if all_prices:
        min_price = min(all_prices)
        max_price = max(all_prices)
        current_price = prices[-1] if prices else 0
        last_pred = pred_prices[-1] if pred_prices else None
        
        if last_pred:
            stats_text = f'Min: ${min_price:,.0f} | Max: ${max_price:,.0f} | Current: ${current_price:,.0f} | Final Pred: ${last_pred:,.0f}'
        else:
            stats_text = f'Min: ${min_price:,.0f} | Max: ${max_price:,.0f} | Latest: ${current_price:,.0f}'
            
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=11, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8, pad=0.5))
    
    # Adjust layout and save with better margins
    mplt.tight_layout(pad=2.0)
    mplt.subplots_adjust(left=0.08, right=0.95, top=0.92, bottom=0.15)
    mplt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    mplt.close()

    print(f"📁 High-quality chart saved to: {save_path}")
def plot_btc_in_terminal_price(data, save_path="btc_price_chart.png", prediction=None, days_to_show=30):
    """
    Plot BTC price data as a timeseries chart in the terminal and save as high-quality image.
    
    Args:
        data (list or dict): List of price data dictionaries or dict with 'historical' key
        save_path (str): Path where to save the plot image (default: "btc_price_chart.png")
        prediction (pandas.DataFrame, optional): DataFrame with 'date' and 'close' columns for forecast data
        days_to_show (int): Number of historical days to display (default: 30 for focused view, use 180 for 6 months)
    """
    # Handle both formats: list of dicts or dict with 'historical' key
    if isinstance(data, dict) and 'historical' in data:
        historical_data = data['historical']
    elif isinstance(data, list):
        historical_data = data
    else:
        print("Error: Data format not supported. Expected list of dicts or dict with 'historical' key")
        return
    
    if not historical_data:
        print("Error: No historical data found")
        return
    
    # Extract dates and closing prices
    dates = []
    prices = []
    highs = []
    lows = []
    opens = []
    volumes = []
    
    for entry in historical_data:
        if isinstance(entry, dict) and 'date' in entry and 'close' in entry:
            try:
                # Parse the date string to datetime object
                date_obj = datetime.strptime(entry['date'], '%Y-%m-%d')
                dates.append(date_obj)
                prices.append(float(entry['close']))
                
                # Extract additional data for enhanced visualization
                if 'high' in entry:
                    highs.append(float(entry['high']))
                if 'low' in entry:
                    lows.append(float(entry['low']))
                if 'open' in entry:
                    opens.append(float(entry['open']))
                if 'volume' in entry:
                    volumes.append(float(entry['volume']))
                    
            except (ValueError, TypeError) as e:
                print(f"Warning: Skipping invalid data entry: {entry}")
                continue
    
    if not dates or not prices:
        print("Error: No valid data points found")
        return
    
    # Sort by date to ensure proper chronological order
    if highs and lows and opens:
        combined = list(zip(dates, prices, highs, lows, opens))
        combined.sort(key=lambda x: x[0])
        dates, prices, highs, lows, opens = zip(*combined)
        # Convert tuples to lists for concatenation later
        dates, prices, highs, lows, opens = list(dates), list(prices), list(highs), list(lows), list(opens)
    else:
        combined = list(zip(dates, prices))
        combined.sort(key=lambda x: x[0])
        dates, prices = zip(*combined)
        # Convert tuples to lists for concatenation later
        dates, prices = list(dates), list(prices)
    
    # Filter to show specified number of days
    if len(dates) > days_to_show:
        dates = dates[-days_to_show:]
        prices = prices[-days_to_show:]
        if highs:
            highs = highs[-days_to_show:]
        if lows:
            lows = lows[-days_to_show:]
        if opens:
            opens = opens[-days_to_show:]
        if days_to_show == 30:
            print(f"📊 Showing last {days_to_show} days of data (1 month)")
        elif days_to_show >= 180:
            print(f"📊 Showing last {days_to_show} days of data (6 months)")
        elif days_to_show >= 90:
            print(f"📊 Showing last {days_to_show} days of data (3 months)")
        else:
            print(f"📊 Showing last {days_to_show} days of data")
    else:
        print(f"📊 Showing all {len(dates)} available days of data")
    
    # Use numeric indices for x-axis to avoid date format issues
    x_indices = list(range(len(dates)))
    
    # Clear any previous plots
    plt.clear_data()
    plt.clear_figure()
    
    # Create the main price chart
    plt.plot(x_indices, prices, marker="dot", label="Close Price")
    
    # Add high/low lines if available
    if highs and len(highs) == len(dates):
        plt.plot(x_indices, highs, color="green", label="High")
    if lows and len(lows) == len(dates):
        plt.plot(x_indices, lows, color="red", label="Low")
    
    # Customize the plot for daily timeseries
    days_shown = len(dates)
    if days_shown == 30:
        title = f"Bitcoin (BTC) - Last {days_shown} Days + Prediction (5 years historical)"
    elif days_shown >= 180:
        title = f"Bitcoin (BTC) - Last {days_shown} Days (6 Months) - 5 years historical"
    elif days_shown >= 90:
        title = f"Bitcoin (BTC) - Last {days_shown} Days (3 Months) - 5 years historical"
    elif days_shown >= 35:
        title = f"Bitcoin (BTC) - Last {days_shown} Days ({days_shown//7} Weeks) - 5 years historical"
    else:
        title = f"Bitcoin (BTC) - {days_shown} Days (5 years historical)"
    plt.title(title)
    plt.xlabel("Days")
    plt.ylabel("Price (USD)")
    
    # Set plot size - wider for 30-day view to accommodate all dates
    if len(dates) <= 45:
        plt.plotsize(150, 35)  # Wider for all daily labels
    else:
        plt.plotsize(120, 35)  # Standard width for longer periods
    
    # Add grid
    plt.grid(True)
    
    # Add custom x-axis labels optimized for different time periods
    if len(dates) > 120:
        # For 6+ months: Show every 2 weeks (14 days)
        step = 14
        tick_indices = list(range(0, len(dates), step))
        tick_labels = [dates[i].strftime('%m/%d') for i in tick_indices]
        plt.xticks(tick_indices, tick_labels)
    elif len(dates) > 60:
        # For 3-6 months: Show every week (7 days)
        step = 7
        tick_indices = list(range(0, len(dates), step))
        tick_labels = [dates[i].strftime('%m/%d') for i in tick_indices]
        plt.xticks(tick_indices, tick_labels)
    elif len(dates) > 30:
        # For 1-3 months: Show every 3-5 days
        step = max(3, len(dates) // 10)
        tick_indices = list(range(0, len(dates), step))
        tick_labels = [dates[i].strftime('%m/%d') for i in tick_indices]
        plt.xticks(tick_indices, tick_labels)
    elif len(dates) > 10:
        # For smaller datasets: Show every 2 days
        step = 2
        tick_indices = list(range(0, len(dates), step))
        tick_labels = [dates[i].strftime('%m/%d') for i in tick_indices]
        plt.xticks(tick_indices, tick_labels)
    else:
        # Show all dates for very small datasets
        tick_labels = [date.strftime('%m/%d') for date in dates]
        plt.xticks(x_indices, tick_labels)
    
    # Calculate statistics
    min_price = min(prices)
    max_price = max(prices)
    current_price = prices[-1]
    
    # Process prediction data if provided
    pred_dates = []
    pred_prices = []
    if prediction is not None and isinstance(prediction, pd.DataFrame):
        if 'date' in prediction.columns and 'close' in prediction.columns and not prediction.empty:
            try:
                # Convert prediction DataFrame
                pred_df = prediction.copy()
                if not pd.api.types.is_datetime64_any_dtype(pred_df['date']):
                    pred_df['date'] = pd.to_datetime(pred_df['date'])
                
                pred_df = pred_df.sort_values('date')
                pred_dates = [pd.Timestamp(date).to_pydatetime() for date in pred_df['date']]
                pred_prices = pred_df['close'].tolist()
                
                # Add prediction to terminal plot
                if pred_dates and pred_prices:
                    # Connect prediction with last historical point
                    # Start prediction from the last historical data point
                    pred_x_indices = list(range(len(dates) - 1, len(dates) - 1 + len(pred_dates)))
                    # Combine last historical price with prediction prices for continuity
                    combined_pred_prices = [prices[-1]] + pred_prices
                    plt.plot(pred_x_indices, combined_pred_prices, marker="dot", label="Prediction", color="orange")
                    
                    print(f"📈 Added {len(pred_prices)} prediction points (connected to historical data)")
            except Exception as e:
                print(f"Warning: Could not process prediction data: {e}")
    
    # Save high-quality image using matplotlib (with prediction if available)
    save_chart_with_matplotlib_extended(dates, prices, highs, lows, pred_dates, pred_prices, save_path, len(dates))
    
    # Display the plot in terminal using plotext
    plt.show()
    
    # Print comprehensive summary statistics
    print(f"\n📊 BTC Price Summary:")
    print(f"   • Historical data points: {len(prices)}")
    if pred_prices:
        print(f"   • Prediction data points: {len(pred_prices)}")
    
    if len(dates) > 1:
        print(f"   • Historical range: {dates[0].strftime('%Y-%m-%d')} to {dates[-1].strftime('%Y-%m-%d')}")
    else:
        print(f"   • Historical date: {dates[0].strftime('%Y-%m-%d')}")
        
    if pred_dates and len(pred_dates) > 0:
        if len(pred_dates) > 1:
            print(f"   • Prediction range: {pred_dates[0].strftime('%Y-%m-%d')} to {pred_dates[-1].strftime('%Y-%m-%d')}")
        else:
            print(f"   • Prediction date: {pred_dates[0].strftime('%Y-%m-%d')}")
    
    print(f"   • Minimum close: ${min_price:,.2f}")
    print(f"   • Maximum close: ${max_price:,.2f}")
    print(f"   • Latest close: ${current_price:,.2f}")
    
    if pred_prices:
        print(f"   • Final prediction: ${pred_prices[-1]:,.2f}")
    
    if len(prices) > 1:
        price_change = current_price - prices[0]
        price_change_percent = (price_change / prices[0]) * 100
        print(f"   • Historical change: ${price_change:,.2f} ({price_change_percent:+.2f}%)")
        
    if pred_prices and prices:
        pred_change = pred_prices[-1] - current_price
        pred_change_percent = (pred_change / current_price) * 100
        print(f"   • Predicted change: ${pred_change:,.2f} ({pred_change_percent:+.2f}%)")
    
    # Show latest entry details if available
    if historical_data:
        latest = historical_data[-1]
        print(f"\n📈 Latest Trading Data ({latest.get('date', 'N/A')}):")
        if 'open' in latest:
            print(f"   • Open: ${latest['open']:,.2f}")
        if 'high' in latest:
            print(f"   • High: ${latest['high']:,.2f}")
        if 'low' in latest:
            print(f"   • Low: ${latest['low']:,.2f}")
        if 'close' in latest:
            print(f"   • Close: ${latest['close']:,.2f}")
        if 'volume' in latest:
            print(f"   • Volume: {latest['volume']:,.0f}")
        if 'change' in latest:
            print(f"   • Daily Change: ${latest['change']:,.2f}")
        if 'changePercent' in latest:
            print(f"   • Daily Change %: {latest['changePercent']:+.2f}%")