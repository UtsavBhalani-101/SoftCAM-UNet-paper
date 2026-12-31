"""Train BagNet + SoftCAM spatial KAN or its parameter-matched MLP control."""
from run_bagnet_softcam_global_context_aptos import main

if __name__=="__main__":
    main(architecture="bagnet_kan")
