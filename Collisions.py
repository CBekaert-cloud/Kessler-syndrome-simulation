import matplotlib.pyplot as plt
import numpy as np
import Plotter

#start out by creating a function to return positions and velocities from text file as an array
def retrieve_posvel(filename):
    data = open(f"info_files\satellite_info_{filename}.txt", 'r')

    time = []
    pos = [0.0, 0.0, 0.0]
    vel = [0.0, 0.0, 0.0]
    count = 0
    index = 0
    len_line = 0
    temp = ''
    record = False
    spaces = 0

    time_temp = ''
    time_num = ''

    pos_total = []
    vel_total = []

    pos_vel = []

    
    for line in data:
        len_line = len(line)
        index = 0

        while index != len_line:
            
            #record the time
            time_temp += line[index]

            if ('Time: ' in time_temp) and ('h' not in time_temp) and (record == False):
                time_num += line[index]
                


            char = line[index]

            if char == '[':
                record = True
            
            if record == True and char != '[':
                if (char == ' ' or char == ']') and (line[index -1] != ' ' and line[index -1] != '['):
                    spaces += 1
                    
                    if spaces == 1:
                        pos[0] = float(temp)

                    elif spaces == 2:
                        pos[1] = float(temp)

                    elif spaces == 3:
                        pos[2] = float(temp)

                    elif spaces == 4:
                        vel[0] = float(temp)

                    elif spaces == 5:
                        vel[1] = float(temp)

                    elif spaces == 6:
                        spaces = 0
                        vel[2] = float(temp)
                        record = False
                        
                        

                        pos_total.append(pos)
                        vel_total.append(vel)
                        time.append(float(time_num))
                        time_temp = ''
                        pos_vel.append(pos + vel)
                        

                        pos = [0.0, 0.0, 0.0]
                        time_num = ''
                    temp = ''

                    count += 1

                else:
                    temp += char


            index += 1
        
    pos_vel = np.array(pos_vel)
    return pos_vel, time

#now need to check for collisions
#start out by obtaining positions and velocities
pos_vel_0, time_0 = retrieve_posvel(0)
pos_vel_1, time_1 = retrieve_posvel(1)

distance = 0
min_distance = 1000000


#initialise variables which check if within a certain distance
col_index = []


#now look at the difference between for all times:
for index in range(0, len(pos_vel_0)):
    r_0 = pos_vel_0[index][:3]
    r_1 = pos_vel_1[index][:3]

    distance = np.linalg.norm(r_0-r_1)
    print(distance)

    if distance < 1000:
        col_index.append(index)

print(min_distance)














