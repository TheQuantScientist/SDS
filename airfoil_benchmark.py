"""Third-dataset replication of the existing paired main experiment."""
import csv
import multiprocessing as mp
import os
import sys
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from systematic_benchmark import run,HEADER

def main():
    jobs=[('airfoil',n,k,810000+n*100+k*10+i)
          for n,ks in [(20,[3,5,8]),(40,[3,5]),(80,[3,5])]
          for k in ks for i in range(4)]
    # Large exact cases first, to distribute work over the available cores.
    jobs.sort(key=lambda j:(j[1]==80 and j[2]==5,j[1]),reverse=True)
    with (ROOT/'airfoil_results.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(HEADER)
        with mp.Pool(min(8,os.cpu_count() or 1)) as pool:
            for count,rows in enumerate(pool.imap_unordered(run,jobs,chunksize=1),1):
                writer.writerows(rows);f.flush()
                print('completed',count,'of',len(jobs),rows[0][:4],flush=True)

if __name__=='__main__':
    mp.freeze_support();main()
