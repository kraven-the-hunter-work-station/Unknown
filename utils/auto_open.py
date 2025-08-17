"""
Auto-open utility for backtesting results
Automatically opens generated files when backtest completes
"""

import os
import platform
import subprocess
import sys
from typing import List, Optional
from utils.logger import log_message

class AutoOpen:
    """Class wrapper for auto-open functionality"""
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.open_delay = 0.5
        
    def open_file(self, file_path: str) -> bool:
        """Open a single file"""
        if not self.enabled:
            return False
        return open_file_automatically(file_path)
    
    def open_files(self, file_paths: List[str]) -> int:
        """Open multiple files"""
        if not self.enabled:
            return 0
        return open_multiple_files(file_paths, self.open_delay)
    
    def open_backtest_results(self, results: dict, open_charts: bool = True, 
                             open_excel: bool = True) -> bool:
        """Open backtest result files"""
        if not self.enabled:
            return False
        return open_backtest_results(results, open_charts, open_excel, True)

def open_file_automatically(file_path: str) -> bool:
    """
    Automatically open a file using the system's default application.
    
    Args:
        file_path: Path to the file to open
        
    Returns:
        True if successful, False otherwise
    """
    try:
        if not os.path.exists(file_path):
            log_message(f"⚠️  File not found: {file_path}")
            return False
        
        system = platform.system().lower()
        
        if system == "windows":
            # Windows - use start command
            os.startfile(file_path)
            
        elif system == "darwin":  # macOS
            # macOS - use open command
            subprocess.run(["open", file_path], check=True)
            
        elif system == "linux":
            # Linux - use xdg-open
            subprocess.run(["xdg-open", file_path], check=True)
            
        else:
            log_message(f"⚠️  Unsupported operating system: {system}")
            return False
        
        log_message(f"📂 Opened: {os.path.basename(file_path)}")
        return True
        
    except Exception as e:
        log_message(f"❌ Failed to open {file_path}: {e}")
        return False

def open_multiple_files(file_paths: List[str], delay_between_opens: float = 0.5) -> int:
    """
    Open multiple files automatically with optional delay.
    
    Args:
        file_paths: List of file paths to open
        delay_between_opens: Delay in seconds between opening files
        
    Returns:
        Number of files successfully opened
    """
    import time
    
    opened_count = 0
    
    for i, file_path in enumerate(file_paths):
        if open_file_automatically(file_path):
            opened_count += 1
            
            # Add delay between opens (except for the last file)
            if i < len(file_paths) - 1 and delay_between_opens > 0:
                time.sleep(delay_between_opens)
    
    if opened_count > 0:
        log_message(f"✅ Successfully opened {opened_count}/{len(file_paths)} files")
    else:
        log_message(f"❌ Failed to open any files")
    
    return opened_count

def open_backtest_results(results: dict, open_charts: bool = True, 
                         open_excel: bool = True, auto_open: bool = True) -> bool:
    """
    Automatically open all backtest result files.
    
    Args:
        results: Results dictionary from backtesting
        open_charts: Whether to open chart files
        open_excel: Whether to open Excel reports
        auto_open: Whether auto-opening is enabled
        
    Returns:
        True if any files were opened
    """
    if not auto_open:
        return False
    
    files_to_open = []
    
    # Add Excel report
    if open_excel and results.get('excel_file'):
        excel_file = results['excel_file']
        if os.path.exists(excel_file):
            files_to_open.append(excel_file)
    
    # Add chart files
    if open_charts and results.get('chart_paths'):
        for chart_path in results['chart_paths']:
            if os.path.exists(chart_path):
                files_to_open.append(chart_path)
    
    if not files_to_open:
        log_message("⚠️  No files to open")
        return False
    
    log_message(f"🚀 Auto-opening {len(files_to_open)} result files...")
    
    # Open files with slight delay to prevent overwhelming the system
    opened_count = open_multiple_files(files_to_open, delay_between_opens=0.3)
    
    return opened_count > 0

def open_results_with_prompt(results: dict) -> bool:
    """
    Ask user if they want to open results and then open them.
    
    Args:
        results: Results dictionary from backtesting
        
    Returns:
        True if files were opened
    """
    files_available = []
    
    if results.get('excel_file') and os.path.exists(results['excel_file']):
        files_available.append(f"📊 Excel Report: {os.path.basename(results['excel_file'])}")
    
    if results.get('chart_paths'):
        for chart_path in results['chart_paths']:
            if os.path.exists(chart_path):
                files_available.append(f"📈 Chart: {os.path.basename(chart_path)}")
    
    if not files_available:
        log_message("⚠️  No result files available to open")
        return False
    
    print(f"\n📁 Generated Files:")
    for file_info in files_available:
        print(f"   {file_info}")
    
    try:
        response = input(f"\n🚀 Open all result files automatically? (y/n): ").lower().strip()
        
        if response in ['y', 'yes', '1', 'true']:
            return open_backtest_results(results, auto_open=True)
        else:
            print("📝 Files saved but not opened. You can open them manually.")
            return False
            
    except (KeyboardInterrupt, EOFError):
        print("\n📝 Files saved but not opened.")
        return False

def create_windows_batch_opener(results: dict, batch_file_name: str = "open_results.bat") -> Optional[str]:
    """
    Create a Windows batch file to open all results.
    
    Args:
        results: Results dictionary from backtesting
        batch_file_name: Name of the batch file to create
        
    Returns:
        Path to the created batch file or None
    """
    if platform.system().lower() != "windows":
        return None
    
    files_to_open = []
    
    if results.get('excel_file') and os.path.exists(results['excel_file']):
        files_to_open.append(results['excel_file'])
    
    if results.get('chart_paths'):
        for chart_path in results['chart_paths']:
            if os.path.exists(chart_path):
                files_to_open.append(chart_path)
    
    if not files_to_open:
        return None
    
    try:
        batch_content = "@echo off\n"
        batch_content += f"echo Opening {len(files_to_open)} backtest result files...\n"
        batch_content += "echo.\n"
        
        for file_path in files_to_open:
            batch_content += f'echo Opening: {os.path.basename(file_path)}\n'
            batch_content += f'start "" "{file_path}"\n'
            batch_content += "timeout /t 1 >nul\n"  # 1 second delay
        
        batch_content += "echo.\n"
        batch_content += "echo All files opened!\n"
        batch_content += "pause\n"
        
        batch_path = os.path.join(os.getcwd(), batch_file_name)
        
        with open(batch_path, 'w') as f:
            f.write(batch_content)
        
        log_message(f"📝 Created batch file: {batch_file_name}")
        log_message(f"💡 Run '{batch_file_name}' to open all results")
        
        return batch_path
        
    except Exception as e:
        log_message(f"❌ Failed to create batch file: {e}")
        return None

def show_file_locations(results: dict) -> None:
    """
    Display the locations of all generated files.
    
    Args:
        results: Results dictionary from backtesting
    """
    print(f"\n📁 GENERATED FILES LOCATIONS:")
    print("=" * 50)
    
    if results.get('excel_file'):
        excel_file = results['excel_file']
        if os.path.exists(excel_file):
            print(f"📊 Excel Report:")
            print(f"   📂 {os.path.dirname(excel_file)}")
            print(f"   📄 {os.path.basename(excel_file)}")
        else:
            print(f"⚠️  Excel file not found: {excel_file}")
    
    if results.get('chart_paths'):
        print(f"\n📈 Charts ({len(results['chart_paths'])}):")
        for i, chart_path in enumerate(results['chart_paths'], 1):
            if os.path.exists(chart_path):
                print(f"   {i}. 📂 {os.path.dirname(chart_path)}")
                print(f"      📄 {os.path.basename(chart_path)}")
            else:
                print(f"   {i}. ⚠️  Chart not found: {chart_path}")
    
    print(f"\n💡 TIP: Navigate to the folder above to view all files")
