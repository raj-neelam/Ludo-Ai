import os

# One math thread per process: experiments already use every core.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

if __name__ == "__main__":
    from lab.app import main
    from lab.players import warm_up

    print("Preparing the AI (the first time takes a little longer)...", flush=True)
    warm_up()
    main()
