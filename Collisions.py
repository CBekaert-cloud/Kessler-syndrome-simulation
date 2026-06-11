#import libraries
import matplotlib.pyplot as plt
import numpy as np
import Plotter

#start out by creating a function to return positions and velocities from text file as an array
def retrieve_posvel(filename):
    data = open(f"info_files\satellite_info_{filename}.txt", 'r')

    time = []
    area = 0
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

    area_temp = ''
    area_num = ''

    pos_total = []
    vel_total = []

    pos_vel = []
    rec_area = True

    
    for line in data:
        len_line = len(line)
        index = 0

        while index != len_line:
            
            #record the time
            time_temp += line[index]
            

            if ('T: ' in time_temp) and ('h' not in time_temp):
                time_num += line[index]
                
            if rec_area == True:
                area_temp += line[index]

                if ('A: ' in area_temp) and ('P' not in area_temp):
                    area_num += line[index]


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
        rec_area = False

    area = float(area_num)
    pos_vel = np.array(pos_vel)
    return pos_vel, time, area




#now need to check for collisions
def check_collision(pos_vel_0, time_0, area_0, pos_vel_1, time_1, area_1):
    distance = 0
    prev_distance = 0
    next_distance = 0

    min_distance = 100000000

    radius_0 = np.sqrt(area_0/np.pi)
    radius_1 = np.sqrt(area_1/np.pi)



    #initialise variables checking collision
    col_pos_0 = np.zeros(3)
    col_vel_0 = np.zeros(3)

    col_pos_1 = np.zeros(3)
    col_vel_1 = np.zeros(3)

    t = 1
    collide = False


    #now look at the difference between for all times:
    for index in range(0, len(pos_vel_0)-1):
        
        r_0 = pos_vel_0[index][:3]
        r_1 = pos_vel_1[index][:3]

        t = 1

        distance = np.linalg.norm(r_0-r_1)

        if distance < min_distance:
            min_distance = distance
        if distance < 10000:
            
            
            prev_distance = np.linalg.norm(pos_vel_0[index-1][:3]-pos_vel_1[index-1][:3])
            next_distance = np.linalg.norm(pos_vel_0[index+1][:3]-pos_vel_1[index-1][:3])

            if (prev_distance - distance) > 0 and (next_distance - distance) > 0:
                col_pos_0 = pos_vel_0[index-1][:3]
                col_vel_0 = pos_vel_0[index-1][3:6]

                col_pos_1 = pos_vel_1[index-1][:3]
                col_vel_1 = pos_vel_1[index-1][3:6]


                while collide == False and t <= 361:
                    
                    col_pos_0 += col_vel_0*0.1
                    col_pos_1 += col_vel_1*0.1

                    distance = np.linalg.norm(col_pos_0 - col_pos_1)

                    if distance < min_distance:
                        min_distance = distance

                    if distance < (radius_0 + radius_1):
                        collide = True

                    t += 1

    return collide, min_distance

pos_vel_0, time_0, area_0 = retrieve_posvel(0)
pos_vel_1, time_1, area_1 = retrieve_posvel(1)

collide = False
min_distance = 0

#need to check between every object, so
for x in range(0,30):
    for y in range(0,30):
        if x != y:
            pos_vel_0, time_0, area_0 = retrieve_posvel(x)
            pos_vel_1, time_1, area_1 = retrieve_posvel(y)

            collide, min_distance = check_collision(pos_vel_0, time_0, area_0, pos_vel_1, time_1, area_1)
            print(f"Collision: {collide}, minimum distance: {min_distance}, between objects ({x} and {y}) with areas: {area_0}, {area_1}")

print("done")


        






#now check for collisions













