import papermill as pm
import time

print("=" * 50)
print("Running Case 1...")
print("=" * 50)

pm.execute_notebook(
    r"C:\Users\tsang\PhantomSponges\run_attack_case1.ipynb",
    r"C:\Users\tsang\PhantomSponges\output_case1.ipynb"
)

print("Case 1 Finished.")

# พัก GPU
print("Waiting 10 minutes...")
time.sleep(600)

print("=" * 50)
print("Running Case 2...")
print("=" * 50)

pm.execute_notebook(
    r"C:\Users\tsang\PhantomSponges\run_attack_case2.ipynb",
    r"C:\Users\tsang\PhantomSponges\output_case2.ipynb"
)

print("All Finished!")