"""Train SoftCAM + Chen decoder using the shared APTOS DDP runner."""
from run_bagnet_softcam_global_context_aptos import main

if __name__ == "__main__":
    main(architecture="softcam_chen")
