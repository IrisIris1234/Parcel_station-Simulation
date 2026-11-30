import random
from collections import deque
from heapq import heappop, heappush
from itertools import count
import math
import statistics
import numpy as np
#base data:
time_simulate=168
start_serve_time = 12
end_serve_time = 20
warm_up_time = 48
#service time(Log-normal distribution) in hours
S0=2/60
alpha=1.0
beta=2.0
sigma=0.5
#arrival rate
Base_normal_rate=12
Peak_rate=40
WeekEnd_rate=25
#reject and lost
T_reject=5/60
T_lost=10/60
#waiting time/Customer Patience
weibull_k=1
weibull_lamda=5/60
max_capacity = 50
max_package = 300
# Locker
Locker_proportion=0.3
locker_limit_hours=48
class Simulator:

    def __init__(self,staff=2,locker=0,retention_day=7,reminder_day=[1],seed=42):
        self.staff=staff
        self.staff_busy=0
        self.haslocker=locker>0
        self.retention_hour=retention_day*24
        self.reminder_day=reminder_day

        self.clock=0
        self.current_numpackage=100
        self.waiting = deque()
        self.areaQ=0.0
        self.areab=0.0
        self.waiting_time=0
        self.abandon = 0
        self.served = 0
        self.expired=0

        self.total_arrivals = 0
        self.total_balked = 0
        self.peak_arrivals = 0
        self.peak_served = 0

        self.fel=[]
        self.event_ids=count()

        self.arrival_rng=random.Random(seed)
        self.service_rng=random.Random(seed+1)
        self.patience_rng=random.Random(seed+2)

        self.clock=start_serve_time
        self.next_arrival_time()

    def next_arrival_time(self):
        if self.clock>time_simulate:
            return
        day=int(self.clock/24)
        hour=self.clock%24
        isweekend= (day%7) in[5,6]

        if 17<=hour<=20:
           rate=Peak_rate
        elif isweekend:
             rate=WeekEnd_rate
        else:
             rate=Base_normal_rate
        next_time=self.clock+self.arrival_rng.expovariate(rate)
        if not(start_serve_time<=int(next_time%24)<=end_serve_time):
            next_time=(int(next_time/24)+1) * 24 + start_serve_time + self.arrival_rng.expovariate(Base_normal_rate)
        heappush(self.fel, (next_time,1,next(self.event_ids),"Arrived",{}))
    def run (self):
        while self.fel and self.clock<=time_simulate:
            event_time = self.fel[0][0]
            if event_time>=time_simulate:
                break
            dt=event_time-self.clock
            if self.clock>warm_up_time:
                self.areaQ+=len(self.waiting)*dt
                self.areab+=self.staff_busy*dt
            self.clock=event_time
            _, _, _, event_type, data = heappop(self.fel)
            if event_type=="Arrived":
                self.handle_arrival()
            elif event_type=="Start_service":
                self.handle_start_service(data)
            elif event_type=="End_service":
                self.handle_end_service()
            elif event_type=="Abandon":
                self.handle_abandon(data)
            elif event_type=="Expire":
                self.expired_handle(data)
    def handle_arrival(self):
        self.next_arrival_time()
        if self.clock > warm_up_time:
            self.total_arrivals += 1
            hour = self.clock % 24
            if 17 <= hour < 20:
                self.peak_arrivals += 1
        if len(self.waiting)>max_capacity:
            if self.clock > warm_up_time: self.total_balked += 1
            return
        package={"id":next(self.event_ids),"arrive_time":self.clock,"status":"waiting"}
        self.current_numpackage+=1
        if self.haslocker and self.arrival_rng.random()<Locker_proportion:
            package["status"]="locker"
            heappush(self.fel,(self.clock+locker_limit_hours,4,next(self.event_ids),"Expire",package))
            if self.clock>warm_up_time:
                self.served+=1
                hour = self.clock % 24
                if 17 <= hour < 20: self.peak_served += 1
            return
        self.waiting.append(package)
        heappush(self.fel,(self.clock+self.retention_hour,4,next(self.event_ids),"Expire",package))

        patience=self.patience_rng.weibullvariate(weibull_k,weibull_lamda)
        heappush(self.fel,(self.clock+patience,3,next(self.event_ids),"Abandon",package))
        self.try_start_service()
    def try_start_service(self):
        while self.staff_busy<self.staff and self.waiting:
            package=self.waiting.popleft()
            package["status"]="serving"
            self.staff_busy+=1
            heappush(self.fel,(self.clock,2,next(self.event_ids),"Start_service",package))
    def handle_start_service(self,package):
        waiting_time = self.clock - package["arrive_time"]
        if self.clock>=warm_up_time:
            self.waiting_time+=waiting_time
        n=len(self.waiting)+self.staff_busy
        Y=self.current_numpackage
        p_exception=min(0.2,Y/1000)
        if self.service_rng.random() < p_exception:
            service_time = T_reject if self.service_rng.random() < 0.5 else T_lost
        else:
            mu_t = S0 * (1 + alpha * (n / 100) + beta* (Y / 300))
            mu_log = math.log(mu_t) - (sigma ** 2) / 2
            service_time = self.service_rng.lognormvariate(mu_log, sigma)
        package["status"]="done"

        heappush(self.fel,(self.clock+service_time,0,next(self.event_ids),"End_service",package))
    def handle_end_service(self):
        self.staff_busy-=1
        self.current_numpackage-=1
        if self.clock>warm_up_time:
            self.served+=1
            hour = self.clock % 24
            if 17 <= hour < 20:
                self.peak_served += 1
        self.try_start_service()
    def handle_abandon(self,package):
        if package["status"]=="waiting":
            self.waiting.remove(package)
            package["status"]="abandon"
            if self.clock >= warm_up_time: self.abandon += 1
            self.current_numpackage -= 1
            self.try_start_service()
    def expired_handle(self,package):
        if package["status"]=="waiting":
            self.waiting.remove(package)
            self.current_numpackage-=1
            day=int(self.clock/24)
            if day in self.reminder_day and self.patience_rng.random()<0.5:
                package["status"]="done"
                if self.clock>warm_up_time:self.served+=1
            else:
                package["status"]="expired"
                if self.clock>warm_up_time:self.expired+=1
            self.try_start_service()
        elif package["status"] == "locker":
            self.current_numpackage -= 1
            package["status"] = "expired"
            if self.clock > warm_up_time: self.expired += 1



def run_experiment(name,staff,locker,rention,reminder):
    wait_time=[]
    lq_list=[]
    util_list=[]
    success_rate_list = []
    peak_served_list = []
    for i in range(30):
        sim=Simulator(staff, locker,rention, reminder, seed=i * 1000)
        sim.run()
        if sim.served>0:
            wait_time.append((sim.waiting_time/sim.served)*60)
        valid_time=time_simulate-warm_up_time
        lq_list.append(sim.areaQ/valid_time)
        util_list.append(sim.areab/(valid_time*staff))
        if sim.total_arrivals > 0:
            success_rate_list.append(sim.served / sim.total_arrivals)
        peak_served_list.append(sim.peak_served)
    print(f"[{name}]")
    if len(wait_time) > 0:
        print(f"  Avg Wait: {statistics.mean(wait_time):.2f} mins")
    else:
        print("  Avg Wait: N/A ")

    print(f"  Avg Queue Length (Lq): {statistics.mean(lq_list):.2f}")
    print(f"  Utilization: {statistics.mean(util_list):.2%}\n")
    if len(success_rate_list) > 0:
        print(f"  Success Rate: {statistics.mean(success_rate_list):.2%} (Served/Arrivals)")
    print(f"  Peak Served (17-20h): {statistics.mean(peak_served_list):.1f} parcels\n")
if __name__ == "__main__":
    run_experiment("Baseline",2,0,7,[1])
    run_experiment("Scenario 1",3,0,6,[1,2,3])
    run_experiment("Scenario 2",2,2,7,[1])
    run_experiment("Scenario 3",3,2,6,[1,2,3])
