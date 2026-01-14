#!/usr/bin/env python3
"""
run_self_learning_bot.py - Versi terbaru dengan FIX untuk error 'close'
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from datetime import datetime
import argparse
import traceback


def main():
    print("\n" + "=" * 70)
    print("🤖 SELF-LEARNING TRADING BOT - IDX 2025")
    print("🎯 Target: Win Rate > 60%")
    print("=" * 70)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["train", "trade", "optimize", "hybrid", "debug"],
        default="hybrid",
        help="Running mode",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=30,  # Kurangi dari 90 ke 30 untuk testing
        help="Days to simulate",
    )
    parser.add_argument(
        "--stocks", type=int, default=3, help="Number of stocks to simulate"
    )

    args = parser.parse_args()

    # Import debug helper
    try:
        from debug_helper import debug_dataframe, fix_column_case

        print("✅ Debug helper loaded")
    except:
        print("⚠️ Debug helper not available")

    # Import integrated bot
    try:
        from integrated_self_learning_bot import IntegratedSelfLearningBot

        print("✅ Integrated bot loaded")
    except ImportError as e:
        print(f"❌ Error importing integrated bot: {e}")
        print("Running existing system...")
        from run_learning_bot import run_learning_bot

        run_learning_bot()
        return

    # Create and run bot dengan ERROR HANDLING
    try:
        bot = IntegratedSelfLearningBot()

        # Update config untuk testing
        bot.config["symbols"] = bot.config["symbols"][: args.stocks]

        if args.mode == "train":
            bot.run(mode="existing", duration_days=args.days)
        elif args.mode == "trade":
            bot.run(mode="self_learning", duration_days=args.days)
        elif args.mode == "optimize":
            bot.run(mode="optimize")
        elif args.mode == "simple":  # MODE BARU
            bot._run_simple_mode()
        else:  # hybrid
            bot.run(mode="hybrid", duration_days=args.days)

    except Exception as e:
        print(f"\n❌ CRITICAL ERROR: {e}")
        print("\n🔧 Traceback:")
        traceback.print_exc()

        # Fallback yang lebih baik
        print("\n🔄 Trying alternative approach...")
        try:
            # Coba run mode yang lebih sederhana
            print("Running in SIMPLE mode for testing...")
            bot.run(mode="existing", duration_days=min(args.days, 10))
        except:
            print("❌ All attempts failed. Please check the errors above.")

    print("\n" + "=" * 70)
    print("✅ PROGRAM SELESAI")
    print("=" * 70)


if __name__ == "__main__":
    main()
