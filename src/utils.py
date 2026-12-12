import os

def uuid_from_member(member) : # gets the uuid from the path
    if member.endswith(".mp4") : # if the file is a video
        uuid = os.path.basename(member) # returns the file name or folder name, rather than the path
        if uuid.startswith("ms-") : # if it is part of the ModelScope subset
            uuid = uuid[3:-4] # removes the ms- and the .mp4
            return uuid
        else :
            return None
    else :
        return None 