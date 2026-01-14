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
            print("\n📚 MODE: Training dengan Existing System")
            bot.run(mode="existing", duration_days=args.days)
        elif args.mode == "trade":
            print("\n💰 MODE: Trading dengan Self-Learning")
            bot.run(mode="self_learning", duration_days=args.days)
        elif args.mode == "optimize":
            print("\n🎯 MODE: Optimization untuk Win Rate >60%")
            bot.run(mode="optimize")
        elif args.mode == "debug":
            print("\n🔍 MODE: Debug Mode")
            bot._debug_mode(args.days)
        else:  # hybrid
            print("\n⚡ MODE: Hybrid (Existing + Self-Learning)")
            bot.run(mode="hybrid", duration_days=args.days)

    except Exception as e:
        print(f"\n❌ CRITICAL ERROR: {e}")
        print("\n🔧 Traceback:")
        traceback.print_exc()

        # Try to run existing system as fallback
        print("\n🔄 Trying to run existing system as fallback...")
        try:
            from run_learning_bot import run_learning_bot

            run_learning_bot()
        except:
            print("❌ Fallback also failed")

    print("\n" + "=" * 70)
    print("✅ PROGRAM SELESAI")
    print("=" * 70)


if __name__ == "__main__":
    main()
