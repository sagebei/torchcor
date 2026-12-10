import torch



class Stimulus:
    """
    A single or periodic external stimulus (forcing term).
    The stimulated region is set with set_stimregion, which takes a
    boolean tensor mask.

    ``props`` dict keys:
    tstart:    time the forcing term starts (float, default: 0.0)
    nstim:     number of forcing term stimuli (int, default: 1)
    period:    period for periodic forcing term (float, default is 1.0)
    duration:  duration of the forcing term (float, default 1.0)
    intensity: intensity of the forcing term (float, default 1.0)
    name:      the name of the forcing term (default: "s2")
    
    """
    def __init__(self,props=None):
        self._tstart : float    = 0.0
        self._nstim  : int      = 1
        self._period : float    = 1.0
        self._duration : float  = 1.0        
        self._intensity : float = 1.0
        self._name      : str   = "s2"
        self.__active: bool     = True
        self.__stim : None

        if props:
            for attribute in self.__dict__.keys():
                if attribute[1:] in props.keys():
                    setattr(self, attribute, props[attribute[1:]])
        self.__tend = self._tstart+self._period*(self._nstim-1)+self._duration


    def set_tstart(self,tstart: float):
        """set_tstart(tstart): sets the starting time of the forcing term to tstart
        """
        self._tstart = tstart
        self.__tend = self._tstart+self._period*(self._nstim-1)+self._duration        

    def set_nstim(self,nstim: int):
        """set_nstim(nstim): sets the total nb of stimuli to nstim
        """
        self._nstim = nstim
        self.__tend = self._tstart+self._period*(self._nstim-1)+self._duration        

    def set_period(self,period: float):
        """set_period(period): sets the period of the forcing term to period
        """
        self._period = period
        self.__tend = self._tstart+self._period*(self._nstim-1)+self._duration        

    def set_duration(self,duration: float):
        """set_duration(duration): sets the duration of the forcing term to duration
        """
        self._duration = duration
        self.__tend = self._tstart+self._period*(self._nstim-1)+self._duration        

    def set_intensity(self,Imax: float):
        """ set_intensity(Imax): sets the intensity of the forcing term to Imax
        """
        self._intensity = Imax

    def set_name(self,name : str):
        """ set_name(name): sets the name of the forcing term to name
        """
        self._name = name

    def set_stimregion(self, streg):
        """
        set_stimregion(streg): sets the points/voxels where the forcing term is applied from the boolean mask streg (squeezed)
        """
        region = torch.squeeze(streg)
        self.__stim = region

    def get_stimregion(self):
        """ get_stimregion() returns the stimulus region
        """
        return(self.__stim)

    def apply_indices_permutation(self, perm_array):
        """apply_indices_permutation(perm_array) applies the permutation specified 
        in perm_array to the stimulated region.
        Used when the nodes are reordered, e.g. to reduce the matrix bandwidth.
        """
        if self.__stim is not None:
            self.__stim = torch.gather(self.__stim, perm_array, name=self._name)
        
    def deactivate(self):
        """deactivate(): sets the active flag to False"""
        self.__active = False   
            
    def activate(self):
        """activate(): sets the active flag to True """
        self.__active = True

    def is_active(self) -> bool:
        """is_active(): returns the active flag.  It is cleared by deactivate() and
        once the time passes the end of the last stimulus, so callers can skip
        finished stimuli.
        """
        return(self.__active)

    def stimulate_tissue_timestep(self,timestep: int, dt) -> bool:
        """
        stimulate_tissue_timestep(timestep, dt) returns True if the tissue is
        stimulated at the integer time step timestep (step size dt)
        """
        if not hasattr(self,'_int_duration'):
            setattr(self, '_int_duration', int(self._duration/dt) )

        if not hasattr(self,'_int_period'):
            setattr(self, '_int_period', int(self._period/dt) )
            
        if not hasattr(self,'_int_tstart'):
            setattr(self, '_int_tstart', int(self._tstart/dt) )

        if not hasattr(self,'_int_tend'):
            setattr(self, '_int_tend', int((self._tstart+self._period*(self._nstim-1)+self._duration)/dt) )

        if self.__active:
            # time steps since tstart
            current_int_time = timestep-self._int_tstart            
            if(current_int_time>=0):
                if ((current_int_time-self._int_tend) >0) :
                    self.__active = False
                else:
                    if (current_int_time%self._int_period< self._int_duration ):
                        return True
        return False

    def stimulate_tissue_timevalue(self,ctime_sim: float) -> bool:    
        """
        stimulate_tissue_timevalue(ctime_sim) returns True if the tissue is
        stimulated at time ctime_sim (float)
        """
        if self.__active:
            # time since tstart
            current_time = ctime_sim-self._tstart
            if(current_time>=0):
                # Passed the last stimulus
                if ((ctime_sim-self.__tend) >0.0) :
                    self.__active = False
                else:
                    if (current_time%self._period<= self._duration ):
                        return True
        return False
    
    def stimApp(self,ctime_sim: float):
        """stimApp(ctime_sim): returns intensity * region if the stimulus is applied at ctime_sim; a zero field otherwise"""
        if self.stimulate_tissue_timevalue(ctime_sim):
            return(self._intensity*self.__stim)
        else:
            return(0.0*self.__stim)
        
    def __call__(self):
        return(self._intensity*self.__stim)
    